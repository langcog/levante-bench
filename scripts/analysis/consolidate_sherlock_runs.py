"""Consolidate the v1 German and Spanish single-task Sherlock jobs.

From the repository root, run with .venv/bin/python and no flags to audit,
--stage to build a local preview, then --publish to archive and migrate GCS.
Publication requires google-cloud-storage and the active gcloud login.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from levante_bench.evaluation.cache import load_cache, save_cache
from levante_bench.evaluation.outputs import write_summary_csv

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/v1"
STAGE = ROOT / ".tmp/sherlock-consolidated"
MODELS = (
    "gemma4-26B-A4B-it",
    "gemma4-31B-it",
    "internvl35-38B",
    "qwen35-27B",
    "qwen35-9B",
)
LABELS = [f"{model}-{lang}" for model in MODELS for lang in ("de", "es")]
REPETITIONS = 10
# CSV/NPY trials and distinct cached responses differ for repeated trials.
COUNTS = {
    "egma-math": (179, 170),
    "matrix-reasoning": (80, 80),
    "mental-rotation": (83, 70),
    "theory-of-mind": (37, 37),
    "trog": (99, 99),
    "vocab": (170, 170),
}
CACHE = "cache/responses.json"
PREFIX = "results/v1/"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def files(root):
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def md5(data):
    # GCS exposes base64 MD5 for ordinary (non-composite) objects.
    return base64.b64encode(hashlib.md5(data, usedforsecurity=False).digest()).decode()


def checksum(path):
    return md5(path.read_bytes())


def discover(root, label):
    """Return ten mappings in task order, with exactly one source per job."""
    tasks = {task: [] for task in COUNTS}
    common = None
    seen = set()
    for job in sorted((root / label).iterdir()):
        if job.name == "baseline":
            continue
        match = re.fullmatch(r"job(\d+)-proc0", job.name)
        require(match and job.is_dir(), f"Unexpected or conflicting destination: {job}")
        job_id = int(match[1])
        require(job_id not in seen, f"Duplicate job: {job}")
        seen.add(job_id)
        attempts = list(job.iterdir())
        require(len(attempts) == 1, f"Missing or ambiguous attempts: {job}")
        run = attempts[0]
        meta = json.loads((run / "metadata.json").read_text())
        (task,) = meta.pop("tasks")
        seed = meta.pop("run_seed")
        require(
            re.fullmatch(r"\d{4}", run.name) and int(run.name) > 0
            and task in tasks and type(seed) is int
            and meta.pop("run_group") == job.name
            and meta.pop("run_subdir") == run.name
            and meta.pop("run_index") == int(run.name)
            and meta.pop("num_runs") == 1
            and meta["dataset_version"] == "v1"
            and meta["model_label"] == label
            and f"{meta['model']}-{meta['model_size']}-{meta['prompt_language']}" == label
            and meta["true_random_option_order"] is True,
            f"Inconsistent metadata: {run}",
        )
        if common is None:
            common = meta
        require(meta == common, f"Mixed model settings: {run}")
        expected = {f"{task}.csv", f"{task}.npy", "metadata.json", "summary.csv", CACHE}
        if task in {"egma-math", "theory-of-mind"}:
            expected.add(f"{task}-by-type.csv")
        require(files(run) == expected, f"Missing or unexpected files: {run}")
        tasks[task].append({
            "job_id": job_id, "run_seed": seed,
            "path": run.relative_to(root).as_posix(),
        })

    for task, sources in tasks.items():
        require(len(sources) == REPETITIONS, f"{label}/{task}: found {len(sources)} jobs")
        sources.sort(key=lambda source: source["job_id"])
    return common, [
        {task: sources[i] for task, sources in tasks.items()}
        for i in range(REPETITIONS)
    ]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def trial_key(row):
    return row["trial_id"], row["item_uid"], str(row["is_correct"])


def merge_run(root, group, common, index, destination):
    cache = {}
    scores = {}
    for task, source in group.items():
        run = root / source["path"]
        rows = read_csv(run / f"{task}.csv")
        responses = load_cache(run / CACHE)
        trials, distinct = COUNTS[task]
        require(
            len(rows) == trials == len(np.load(run / f"{task}.npy", allow_pickle=False))
            and len(responses) == distinct
            and all(row["is_correct"] in ("True", "False") for row in rows)
            and {trial_key(r) for r in rows} == {trial_key(r) for r in responses.values()},
            f"Trial, array or cache mismatch: {run}",
        )
        require(not cache.keys() & responses.keys(), f"Cache key collision: {run}")
        cache.update(responses)
        scores[task] = sum(r["is_correct"] == "True" for r in rows) / trials
        expected = [{"task_id": task, "accuracy": f"{scores[task]:.4f}"}]
        require(read_csv(run / "summary.csv") == expected, f"Summary mismatch: {run}")
        if destination is not None:
            destination.mkdir(parents=True, exist_ok=True)
            for path in run.glob(f"{task}*"):
                shutil.copyfile(path, destination / path.name)

    if destination is not None:
        metadata = {
            **common, "tasks": list(scores), "run_index": index,
            "run_subdir": f"{index:04d}", "num_runs": REPETITIONS,
            "run_group": None, "run_seed": None, "task_sources": group,
        }
        (destination / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        save_cache(destination / CACHE, cache)
        write_summary_csv(destination, scores)


def build(root, stage=None):
    """Audit every input, optionally writing to an empty staging directory."""
    runs = {}
    originals = {}
    jobs = set()
    for label in LABELS:
        common, groups = discover(root, label)
        for index, group in enumerate(groups, 1):
            name = f"{label}/{index:04d}"
            runs[name] = group
            for source in group.values():
                require(source["job_id"] not in jobs, f"Reused job: {source}")
                jobs.add(source["job_id"])
                path = source["path"]
                for rel in sorted(files(root / path)):
                    originals[f"{path}/{rel}"] = checksum(root / path / rel)
            merge_run(root, group, common, index, stage / name if stage else None)
    manifest = {"runs": runs, "originals": originals}
    if stage:
        outputs = {rel: checksum(stage / rel) for rel in sorted(files(stage))}
        for name, group in runs.items():
            for source in group.values():
                run = source["path"]
                for rel in files(root / run) - {CACHE, "metadata.json", "summary.csv"}:
                    require(outputs[f"{name}/{rel}"] == originals[f"{run}/{rel}"],
                            f"Copy mismatch: {name}/{rel}")
        manifest["outputs"] = outputs
    return manifest


def stage_runs(root, stage):
    """Build atomically; never replace a differing local preview."""
    stage.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=stage.parent) as tmp:
        preview = Path(tmp) / "preview"
        manifest = build(root, preview / PREFIX)
        (preview / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if stage.exists():
            require(files(stage) == files(preview) and all(
                checksum(stage / rel) == checksum(preview / rel) for rel in files(preview)
            ), f"Conflicting staging directory: {stage}")
        else:
            preview.rename(stage)
    return manifest


def inventory(bucket, prefix):
    return {
        blob.name.removeprefix(prefix): blob
        for blob in bucket.list_blobs(
            prefix=prefix, fields="items(name,md5Hash,generation),nextPageToken"
        )
    }


def active_objects(bucket):
    objects = {}
    for label in LABELS:
        for rel, blob in inventory(bucket, PREFIX + label + "/").items():
            if not rel.startswith("baseline/"):
                objects[f"{label}/{rel}"] = blob
    return objects


def verify(objects, expected, *, partial=False):
    for path, blob in objects.items():
        require(path in expected and expected[path] == blob.md5_hash,
                f"Unexpected or changed GCS object: {blob.name}")
    if not partial:
        missing = expected.keys() - objects.keys()
        require(not missing, f"Missing {len(missing)} objects: {min(missing, default='')}")


def publish(manifest, bucket, stage):
    """Resume only our own migration. Never overwrite or delete by prefix."""
    originals = manifest["originals"]
    outputs = manifest["outputs"]
    migration = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    archive = f"archive/sherlock/{migration}/"
    record = bucket.blob(archive + "manifest.json")
    active = active_objects(bucket)
    archived = inventory(bucket, archive + PREFIX)
    resuming = record.exists()
    if resuming:
        saved = json.loads(record.download_as_bytes())
        generations = saved.pop("generations")
        require(saved == manifest and generations.keys() == originals.keys(),
                "Archived manifest mismatch")
        verify(active, originals | outputs, partial=True)
        verify(archived, originals, partial=True)
        if not originals.keys() <= active.keys():
            # Interrupted retirement is safe to resume only with both full copies.
            verify(archived, originals)
            require(outputs.keys() <= active.keys(), "Missing numbered outputs")
    else:
        verify(active, originals)
        require(not archived, f"Archive already exists: {archive}")
        generations = {path: blob.generation for path, blob in active.items()}

    def check_generations(objects):
        for path in originals.keys() & objects.keys():
            require(objects[path].generation == generations[path],
                    f"Source generation changed: {path}")

    check_generations(active)
    data = json.dumps({**manifest, "generations": generations}, indent=2).encode()
    if not resuming:
        record.upload_from_string(data, content_type="application/json", if_generation_match=0)

    def verify_archive():
        verify(inventory(bucket, archive), {
            "manifest.json": md5(data),
            **{PREFIX + path: digest for path, digest in originals.items()},
        })

    def backup(path):
        bucket.copy_blob(active[path], bucket, archive + PREFIX + path,
                         if_source_generation_match=generations[path], if_generation_match=0)

    def upload(path):
        bucket.blob(PREFIX + path).upload_from_filename(
            str(stage / PREFIX / path), if_generation_match=0,
        )

    def retire(path):
        bucket.delete_blob(PREFIX + path, if_generation_match=generations[path])

    print(f"Reconciled sources. Archive: gs://{bucket.name}/{archive}", flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(backup, originals.keys() - archived.keys()))
        verify_archive()
        print("Archive verified. Publishing numbered runs.", flush=True)
        list(pool.map(upload, outputs.keys() - active.keys()))
        current = active_objects(bucket)
        remaining = {p: originals[p] for p in originals.keys() & active.keys()}
        verify(current, remaining | outputs)
        check_generations(current)
        verify_archive()
        print(f"Both copies verified. Retiring {len(remaining)} originals.", flush=True)
        list(pool.map(retire, remaining))
    verify(active_objects(bucket), outputs)
    verify_archive()
    print(f"Verified {len(outputs)} active objects and {len(originals)} archived originals.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--stage", action="store_true", help="Write a verified local preview")
    flags.add_argument("--publish", action="store_true", help="Archive and replace GCS jobs")
    args = parser.parse_args()
    if not (args.stage or args.publish):
        manifest = build(SOURCE)
        print(json.dumps(manifest["runs"], indent=2))
        return
    manifest = stage_runs(SOURCE, STAGE)
    print(f"Verified {len(manifest['runs'])} runs, {len(manifest['originals'])} sources, "
          f"{len(manifest['outputs'])} outputs. Manifest: {STAGE / 'manifest.json'}", flush=True)
    if args.publish:
        from google.cloud import storage
        from google.oauth2.credentials import UserAccessTokenCredentials

        client = storage.Client(project="", credentials=UserAccessTokenCredentials())
        publish(manifest, client.bucket("levante-bench"), STAGE)


if __name__ == "__main__":
    main()
