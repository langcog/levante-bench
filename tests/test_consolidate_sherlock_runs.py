"""Offline tests for the one-time v1 Sherlock migration."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.analysis import consolidate_sherlock_runs as migration


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    label = "model-9B-de"
    monkeypatch.setattr(migration, "LABELS", [label])
    monkeypatch.setattr(migration, "REPETITIONS", 2)
    monkeypatch.setattr(migration, "COUNTS", {"vocab": (3, 2), "trog": (3, 2)})
    root = tmp_path / "source"
    for job, task in [(11, "vocab"), (2, "vocab"), (9, "trog"), (21, "trog")]:
        group = f"job{job}-proc0"
        attempt = 4 if job == 2 else 1
        run = root / label / group / f"{attempt:04d}"
        run.mkdir(parents=True)
        (run / "metadata.json").write_text(json.dumps({
            "tasks": [task], "model_label": label, "model": "model", "model_size": "9B",
            "prompt_language": "de", "dataset_version": "v1", "num_runs": 1,
            "run_group": group, "run_subdir": run.name, "run_index": attempt,
            "run_seed": 2**60 + job, "true_random_option_order": True,
        }))
        (run / f"{task}.csv").write_text(
            "trial_id,item_uid,is_correct\n1,x,True\n1,x,True\n2,y,False\n"
        )
        np.save(run / f"{task}.npy", np.zeros((3, 2)))
        migration.write_summary_csv(run, {task: 2 / 3})
        migration.save_cache(run / migration.CACHE, {
            f"{task}-1": {"trial_id": "1", "item_uid": "x", "is_correct": True},
            f"{task}-2": {"trial_id": "2", "item_uid": "y", "is_correct": False},
        })
    return root, tmp_path / "stage", root / label / "job2-proc0/0004"


def test_pairing_retry_scores_and_safe_rerun(jobs):
    root, stage, retry = jobs
    plan = migration.build(root)
    assert not stage.exists()
    manifest = migration.stage_runs(root, stage)
    assert manifest["runs"] == plan["runs"]
    first = stage / migration.PREFIX / "model-9B-de/0001"
    meta = json.loads((first / "metadata.json").read_text())
    assert meta["run_seed"] is None and meta["run_group"] is None
    assert meta["run_index"] == 1 and meta["run_subdir"] == "0001"
    assert meta["task_sources"]["vocab"] == {
        "job_id": 2, "run_seed": 2**60 + 2, "path": retry.relative_to(root).as_posix()
    }
    assert meta["task_sources"]["trog"]["job_id"] == 9
    assert len(migration.load_cache(first / migration.CACHE)) == 4
    assert migration.read_csv(first / "summary.csv") == [
        {"task_id": task, "accuracy": "0.6667"} for task in ("vocab", "trog")
    ]
    assert migration.stage_runs(root, stage) == manifest
    (first / "summary.csv").write_text("do not replace")
    with pytest.raises(ValueError, match="Conflicting staging"):
        migration.stage_runs(root, stage)
    assert (first / "summary.csv").read_text() == "do not replace"


@pytest.mark.parametrize("problem", ["collision", "summary", "missing", "ambiguous", "metadata"])
def test_fail_closed(jobs, problem):
    root, stage, run = jobs
    if problem == "collision":
        cache = migration.load_cache(run / migration.CACHE)
        cache["trog-1"] = cache.pop("vocab-1")
        migration.save_cache(run / migration.CACHE, cache)
    elif problem == "summary":
        migration.write_summary_csv(run, {"vocab": 0.5})
    elif problem == "missing":
        (run / "vocab.npy").unlink()
    elif problem == "ambiguous":
        (run.parent / "0001").mkdir()
    else:
        path = run / "metadata.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "prompt_language": "es"}))
    with pytest.raises(ValueError):
        migration.stage_runs(root, stage)
    assert not stage.exists()


class FakeBlob:
    def __init__(self, bucket, name):
        self.bucket = bucket
        self.name = name
        self.generation = 1

    def exists(self):
        return self.name in self.bucket.objects

    def download_as_bytes(self):
        return self.data

    def upload_from_string(self, data, *, if_generation_match, **kwargs):
        assert if_generation_match == 0 and not self.exists()
        self.data = data
        self.md5_hash = migration.md5(data)
        self.bucket.objects[self.name] = self

    def upload_from_filename(self, path, **kwargs):
        self.upload_from_string(Path(path).read_bytes(), **kwargs)


class FakeBucket:
    name = "test"

    def __init__(self):
        self.objects = {}

    def blob(self, name):
        return self.objects.get(name, FakeBlob(self, name))

    def list_blobs(self, prefix, fields):
        return [v for k, v in self.objects.items() if k.startswith(prefix)]

    def copy_blob(self, source, bucket, name, *, if_source_generation_match, **kwargs):
        assert if_source_generation_match == source.generation
        bucket.blob(name).upload_from_string(source.data, **kwargs)

    def delete_blob(self, name, *, if_generation_match):
        assert if_generation_match == self.objects[name].generation
        del self.objects[name]


def test_publish_resume_and_generation_guard(jobs, monkeypatch):
    root, stage, _ = jobs
    manifest = migration.stage_runs(root, stage)
    bucket = FakeBucket()
    for path in manifest["originals"]:
        bucket.blob(migration.PREFIX + path).upload_from_filename(root / path, if_generation_match=0)
    original = next(iter(bucket.objects.values()))
    with monkeypatch.context() as patch:
        def interrupt(*args, **kwargs):
            raise RuntimeError("interrupted")

        patch.setattr(FakeBlob, "upload_from_filename", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            migration.publish(manifest, bucket, stage)
    assert len(migration.active_objects(bucket)) == len(manifest["originals"])
    original.generation += 1
    with pytest.raises(ValueError, match="generation changed"):
        migration.publish(manifest, bucket, stage)
    original.generation -= 1
    migration.publish(manifest, bucket, stage)
    migration.publish(manifest, bucket, stage)
    assert migration.active_objects(bucket).keys() == manifest["outputs"].keys()
    assert len(migration.inventory(bucket, "archive/")) == len(manifest["originals"]) + 1


def test_bad_upload_prevents_retirement(jobs, monkeypatch):
    root, stage, _ = jobs
    manifest = migration.stage_runs(root, stage)
    bucket = FakeBucket()
    for path in manifest["originals"]:
        bucket.blob(migration.PREFIX + path).upload_from_filename(root / path, if_generation_match=0)
    path = next(iter(manifest["outputs"]))
    (stage / migration.PREFIX / path).write_text("corrupt")
    with pytest.raises(ValueError, match="changed GCS object"):
        migration.publish(manifest, bucket, stage)
    assert manifest["originals"].keys() <= migration.active_objects(bucket).keys()
