"""Run inside a GPU allocation, with the submitted source tree on PYTHONPATH."""

import csv
import json
import os
import re
import shutil
import sys
import tempfile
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

        ministral = experiment in {"ministral-3B", "ministral-8B", "ministral-14B"}
        if ministral:
            from levante_bench.runtime.modeling import build_model, resolve_model_config

            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("Ministral pilot requires BF16")
            cfg = resolve_model_config("ministral", {"size": experiment.split("-")[1]})
            model_id = cfg["hf_name"]
            model = build_model("ministral", cfg, "cuda", auto_load=False)
        elif experiment in {"27B", "0.8B"}:
            model_id = f"Qwen/Qwen3.5-{experiment}"
            model = Qwen35Model(
                model_name=model_id,
                device="cuda",
                dtype="bfloat16",
                attn_implementation="sdpa",
            )
        else:
            raise ValueError("Unknown pilot model")
        # Paper baseline: _defaults.yaml thinking budget and the 1024-token sbatch cap.
        max_new_tokens = 1024
        thinking_budget = 0 if ministral else 512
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
        model.thinking_budget = thinking_budget
        model.load()
        if ministral:
            info["revision"] = getattr(model.model.config, "_commit_hash", None)
            info["images"] = [trial["option_image_paths"] for trial in trials]
            (out / "runtime.json").write_text(json.dumps(info, indent=2))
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
    if cfg.get("sds_pairs"):
        if len(cfg.models) != 1:
            raise ValueError("SDS pair matching runs one model per job")
        model_cfg = cfg.models[0]
        sys.path.insert(0, str(Path("scripts/analysis").resolve()))
        import argparse
        import sds_pairs

        csv_path = out / "sds_pairs.csv"
        sds_pairs.cmd_run(
            argparse.Namespace(
                model=str(model_cfg["name"]),
                size=str(model_cfg["size"]),
                version=version,
                device="cuda",
                orders=int(cfg.get("orders", 10)),
                max_boards=int(cfg["max_boards"]) if cfg.get("max_boards") else None,
                seed=int(cfg.get("seed", 0)),
                prompt=str(cfg.get("prompt", "default")),
                distinct=bool(cfg.get("distinct", True)),
                chat=bool(cfg.get("chat", False)),
                chat_no_restate=bool(cfg.get("chat_no_restate", False)),
                thinking_budget=model_cfg.get("thinking_budget"),
                max_new_tokens=model_cfg.get("max_new_tokens"),
                dtype=model_cfg.get("dtype"),
                attn_implementation=model_cfg.get("attn_implementation"),
                output=csv_path,
                # The folder is named by job ID, so a CSV here is from before a preemption.
                resume=True,
            )
        )
        OmegaConf.save(cfg, out / "experiment.yaml", resolve=True)
        with csv_path.open(encoding="utf-8") as handle:
            answers = sum(1 for _ in csv.DictReader(handle))
        boards = sds_pairs.bank_boards(version)
        if cfg.get("max_boards"):
            n = int(cfg["max_boards"])
            boards = boards[:: max(1, len(boards) // n)][:n]
        expected = sum(sds_pairs.STEPS[len(b)] for b in boards) * int(cfg.get("orders", 10))
        if answers != expected:
            raise RuntimeError(f"Expected {expected} SDS answers, got {answers}")
        return
    ministral_eval = experiment == "ministral.yaml" or (
        experiment.startswith("ministral_") and experiment.endswith(".yaml")
    )
    if ministral_eval and "SLURM_ARRAY_TASK_ID" in os.environ:
        if int(os.environ["SLURM_ARRAY_TASK_COUNT"]) != cfg.num_runs:
            raise ValueError("Array size must match the requested number of runs")
        cfg.num_runs = 1
    OmegaConf.save(cfg, out / "experiment.yaml", resolve=True)
    if experiment.endswith("_forced.yaml"):
        os.environ["FORCE_BINARY_LABEL_SCORING"] = "1"
    math_fix = re.fullmatch(
        r"sherlock_math_fix_.+_(?:en|de)_(none|ns_id|counting|ns_comp|spell|i18n|all)_egma-math\.yaml",
        experiment,
    )
    if math_fix:
        os.environ["LEVANTE_MATH_FIXES"] = math_fix.group(1)
    if experiment.startswith("sherlock_qwen_fix_"):
        # Paper math prompts, so this rerun changes only the Qwen generation code.
        os.environ["LEVANTE_MATH_FIXES"] = "none"
    if ministral_eval:
        # Read repeated trials from job-local storage, not group home.
        with tempfile.TemporaryDirectory() as staging:
            cfg.data_root = str(shutil.copytree(root, Path(staging) / "data"))
            results = run_eval(cfg)
        if len(results) != cfg.num_runs:
            raise RuntimeError(f"Expected {cfg.num_runs} runs, got {len(results)}")
    elif cfg.get("prompt_variants"):
        # One task, several prompt templates, each in its own results folder.
        if len(cfg.tasks) != 1 or not cfg.get("run_seeds"):
            raise ValueError("prompt_variants needs one task and run_seeds")
        results = {}
        for name, template_id in cfg.prompt_variants.items():
            variant = cfg.copy()
            variant.output_dir = str(out / "eval" / name)
            variant.task_overrides = {cfg.tasks[0]: {"prompt_template_id": template_id}}
            for key, summary in run_eval(variant).items():
                results[f"{name}:{key}"] = summary
        expected = len(cfg.prompt_variants) * len(cfg.models) * cfg.num_runs
        if len(results) != expected:
            raise RuntimeError(f"Expected {expected} runs, got {len(results)}")
    else:
        results = run_eval(cfg)
    if len(results) < len(cfg.models):
        raise RuntimeError("Missing model outputs")
    for summary in results.values():
        with Path(summary).open(encoding="utf-8") as f:
            completed = {row["task_id"] for row in csv.DictReader(f)}
        if set(cfg.tasks) - completed:
            raise RuntimeError(
                f"Missing tasks in {summary}: {set(cfg.tasks) - completed}"
            )
        if experiment.endswith("_forced.yaml"):
            task_csv = Path(summary).with_name("vocab.csv").parent
            for task in cfg.tasks:
                with (task_csv / f"{task}.csv").open(encoding="utf-8") as handle:
                    methods = {row["parse_method"] for row in csv.DictReader(handle)}
                if methods != {"choice_binary_logits_forced"}:
                    raise RuntimeError(
                        f"Forced scoring fell back on {task}: {sorted(methods)}"
                    )


if __name__ == "__main__":
    main(*sys.argv[1:])
