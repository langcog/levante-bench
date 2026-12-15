"""Run inside a GPU allocation, with the submitted source tree on PYTHONPATH."""

import csv
import json
import sys
from pathlib import Path


def main(action, output, version, experiment):
    import torch
    import torchvision
    import transformers
    from omegaconf import OmegaConf

    from levante_bench.config import get_task_def
    from levante_bench.evaluation.runner import run_eval

    out = Path(output)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable: inspect driver, Torch runtime and allocation"
        )
    x = torch.ones((16, 16), device="cuda")
    if (x @ x)[0, 0].item() != 16:
        raise RuntimeError("CUDA matmul failed")
    info = {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "torchvision": torchvision.__version__,
        "gpu": torch.cuda.get_device_name(),
        "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
    }
    print(info)
    (out / "runtime.json").write_text(json.dumps(info, indent=2))
    if action == "smoke":
        return
    root = Path.cwd() / "data"
    if action == "pilot":
        from levante_bench.models.qwen35 import Qwen35Model
        from levante_bench.tasks.vocab import VocabDataset

        if experiment not in {"27B", "0.8B"}:
            raise ValueError("Explicit Qwen3.5 pilot size required")
        model_id = f"Qwen/Qwen3.5-{experiment}"
        # Paper baseline: _defaults.yaml thinking budget and the 1024-token sbatch cap.
        max_new_tokens = 1024
        thinking_budget = 512
        info.update(
            model_id=model_id,
            dtype="bfloat16",
            attention="sdpa",
            max_new_tokens=max_new_tokens,
            thinking_budget=thinking_budget,
        )
        (out / "runtime.json").write_text(json.dumps(info, indent=2))
        print("Pilot:", model_id, max_new_tokens, thinking_budget)
        task = get_task_def("vocab", version, data_root=root)
        dataset = VocabDataset(task_def=task, version=version, data_root=root)
        trials = [dataset[i] for i in range(5)]
        model = Qwen35Model(
            model_name=model_id,
            device="cuda",
            dtype="bfloat16",
            attn_implementation="sdpa",
        )
        model.thinking_budget = thinking_budget
        model.load()
        parsed = 0
        with (out / "pilot.jsonl").open("w") as f:
            for trial in trials:
                trial["max_new_tokens"] = max_new_tokens
                result = model.evaluate_trial(trial)
                print(json.dumps(result, default=str), file=f, flush=True)
                parsed += result.get("predicted_label") in trial["option_labels"]
        print(f"Parsed {parsed}/5 labels; inspect pilot.jsonl before scaling")
        if parsed != 5:
            raise RuntimeError("Incomplete pilot")
        return
    if action != "eval":
        raise ValueError(action)
    cfg = OmegaConf.load(Path("configs/experiments") / experiment)
    if not cfg.get("tasks") or not cfg.get("models"):
        raise ValueError(
            "Expected runner-style experiment with explicit tasks and models"
        )
    cfg.merge_with(
        {
            "data_root": str(root),
            "output_dir": str(out / "eval"),
            "version": version,
            "device": "cuda",
        }
    )
    OmegaConf.save(cfg, out / "experiment.yaml", resolve=True)
    results = run_eval(cfg)
    if len(results) < len(cfg.models):
        raise RuntimeError("Missing model outputs")
    for summary in results.values():
        with Path(summary).open() as f:
            completed = {row["task_id"] for row in csv.DictReader(f)}
        if set(cfg.tasks) - completed:
            raise RuntimeError(
                f"Missing tasks in {summary}: {set(cfg.tasks) - completed}"
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
