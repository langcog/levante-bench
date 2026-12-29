"""Offline transport and Slurm contract tests. No SSH or real allocations."""

import contextlib
import io
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import launch


class TestClient(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.scratch = Path(tmp.name)
        group = tempfile.TemporaryDirectory()
        self.addCleanup(group.cleanup)
        self.group_home = Path(group.name)
        self.keep = self.group_home / "levante-bench"
        keep_patch = patch.object(launch, "KEEP", str(self.keep))
        keep_patch.start()
        self.addCleanup(keep_patch.stop)
        self.commands = []
        self.real_run = launch.run
        self.addCleanup(os.chdir, Path.cwd())

    def call(self, *args):
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["launch", *args]),
            patch.object(launch, "run", self.transport),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):
            launch.main()
        return output.getvalue()

    def transport(self, *cmd, **kw):
        if cmd[0] == "ssh":
            args = shlex.split(cmd[-1])[4:]
            script = kw["input"]
            if "exec sbatch" in script:
                self.commands.append(args)
                return
            return self.real_run(
                "bash",
                "-s",
                "--",
                *args,
                **kw,
                env=dict(
                    os.environ,
                    SCRATCH=str(self.scratch),
                    HOME=str(self.scratch),
                    GROUP_HOME=str(self.group_home),
                ),
            )
        if cmd[0] == "rsync":
            cmd = [arg.removeprefix("sherlock:") for arg in cmd]
        return self.real_run(*cmd, **kw)

    def test_preview_and_validation(self):
        for profile in launch.PROFILES:
            self.assertIn("Preview only", self.call("probe", "--profile", profile))
        self.assertFalse(list(self.scratch.iterdir()))
        for args in [
            ("smoke",),
            ("logs", "-1"),
            ("eval", "--env", "9", "--version", "../"),
            ("probe", "--reuse", "../"),
            ("setup", "--version", "x"),
        ]:
            with self.assertRaises(SystemExit):
                self.call(*args)

    def test_probe_round_trip(self):
        self.call("probe", "--submit")
        path, *args = self.commands[0]
        self.assertTrue(str(path).startswith(str(self.keep) + "/runs/run."))
        self.assertIn("--constraint=GPU_SKU:H100_SXM5|GPU_SKU:H200_SXM5", args)
        self.assertIn("owners", args)
        self.assertFalse((Path(path) / "data").exists())
        env = dict(
            os.environ,
            SCRATCH=str(self.scratch),
            GROUP_HOME=str(self.group_home),
            SLURM_JOB_ID="123",
            SLURM_SUBMIT_DIR=path,
        )
        script = "function nvidia-smi() { echo fake; }; source scripts/sherlock/job.sbatch probe 0 - -"
        subprocess.run(["bash", "-c", script], cwd=path, env=env, check=True)
        self.assertTrue(
            (self.scratch / "levante-bench/results/123/nvidia-smi.txt").exists()
        )
        self.assertTrue((self.keep / "results/123/nvidia-smi.txt").exists())
        (Path(path) / "pyproject.toml").write_text("changed")
        result = subprocess.run(
            ["bash", "-c", script], cwd=path, env=env, capture_output=True, check=False
        )
        self.assertNotEqual(result.returncode, 0)
        with patch.object(Path, "home", return_value=self.scratch):
            log = self.keep / "logs/123.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("test")
            with patch.object(launch, "ROOT", self.scratch):
                self.call("fetch", "123")
            self.assertEqual(
                (self.scratch / "levante-sherlock-results/123/123.log").read_text(),
                "test",
            )

    def test_asset_scope_and_reuse(self):
        base = self.scratch / "data/assets"
        images = base / "v1/visual/vocab"
        images.mkdir(parents=True)
        (images / "test.png").write_bytes(b"fake")
        (base / "manifest.csv").write_text("task")
        (images / "exclude.csv").write_text("excluded")
        (base / "v1/not_visual.png").touch()
        translations = base / "v1/translations"
        translations.mkdir()
        (translations / "item-bank-translations.csv").write_text("item_id\n")
        with patch.object(launch, "ROOT", self.scratch):
            folder, files = launch.assets("v1")
            self.assertEqual(
                set(files),
                {
                    "manifest.csv",
                    "v1/visual/vocab/test.png",
                    "v1/translations/item-bank-translations.csv",
                },
            )
            (images / "link.png").symlink_to(base / "manifest.csv")
            with self.assertRaises(SystemExit):
                launch.assets("v1")
        with patch.object(launch, "assets", return_value=(folder, files)):
            self.call(
                "pilot",
                "--pilot-size",
                "27B",
                "--env",
                "33",
                "--version",
                "v1",
                "--submit",
            )
            self.assertIn("--mem=96G", self.commands[0])
            self.assertEqual(self.commands[0][-1], "27B")
            first = Path(self.commands[0][0])
            self.call(
                "eval",
                "--env",
                "33",
                "--version",
                "v1",
                "--submit",
                "--experiment",
                "qwen35_4b.yaml",
                "--reuse",
                first.name,
            )
            second = Path(self.commands[1][0])
            self.assertNotEqual(first, second)
            for path in [first, second]:
                subprocess.run(
                    ["sha256sum", "--quiet", "-c", "inputs.sha256"],
                    cwd=path,
                    check=True,
                )
            self.assertTrue(
                (first / "data/assets/manifest.csv").samefile(
                    second / "data/assets/manifest.csv"
                )
            )

    def test_large_model_guard(self):
        common = ("--env", "33", "--version", "v1")
        with self.assertRaises(SystemExit):
            self.call("pilot", *common)
        for args in [
            ("pilot", "--pilot-size", "27B"),
            ("eval", "--experiment", "sherlock_qwen35_27b.yaml"),
        ]:
            for profile in ["48gb", "dev", "public", "hns"]:
                with self.assertRaises(SystemExit):
                    self.call(*args, *common, "--profile", profile)
            with patch.object(launch, "assets", return_value=(self.scratch, {})):
                preview = self.call(*args, *common, "--profile", "80gb")
                self.assertIn("GPU_MEM:80GB|GPU_MEM:141GB", preview)
                self.assertIn("--mem=96G", preview)
                if args[0] == "eval":
                    self.assertIn("--time=240", preview)
                    chained = self.call(
                        *args, *common, "--profile", "80gb", "--after", "99"
                    )
                    self.assertIn("--dependency=afterok:99", chained)
                else:
                    self.assertIn("--time=60", preview)
        with patch.object(launch, "assets", return_value=(self.scratch, {})):
            for name in ("sherlock_qwen35_27b_de.yaml", "sherlock_qwen35_27b_es.yaml"):
                preview = self.call(
                    "eval",
                    "--experiment",
                    name,
                    *common,
                    "--profile",
                    "80gb",
                )
                self.assertIn("--time=240", preview)
                self.assertIn("--mem=96G", preview)
                self.assertIn("GPU_MEM:80GB|GPU_MEM:141GB", preview)
        with patch.object(launch, "assets", return_value=(self.scratch, {})):
            expected = {
                "sherlock_qwen35_27b_es_theory-of-mind.yaml": "--time=60",
                "sherlock_qwen35_27b_de_egma-math.yaml": "--time=240",
                "sherlock_qwen35_27b_de_trog.yaml": "--time=120",
                "sherlock_gemma4_31b_es_theory-of-mind.yaml": "--time=60",
                "sherlock_gemma4_31b_de_vocab.yaml": "--time=240",
                "sherlock_gemma4_26b_de_vocab.yaml": "--time=240",
            }
            for name, limit in expected.items():
                with self.assertRaises(SystemExit):
                    self.call("eval", "--experiment", name, *common, "--profile", "48gb")
                preview = self.call(
                    "eval", "--experiment", name, *common, "--profile", "80gb"
                )
                self.assertIn(limit, preview)
                self.assertIn("--mem=96G", preview)
                self.assertIn("GPU_MEM:80GB|GPU_MEM:141GB", preview)
            name = "sherlock_internvl35_38b_de_theory-of-mind.yaml"
            with self.assertRaises(SystemExit):
                self.call("eval", "--experiment", name, *common, "--profile", "48gb")
            preview = self.call(
                "eval", "--experiment", name, *common, "--profile", "80gb"
            )
            self.assertIn("--time=60", preview)
            self.assertIn("--mem=160G", preview)
            self.assertIn("GPU_MEM:80GB|GPU_MEM:141GB", preview)
            name = "sherlock_qwen35_9b_de_theory-of-mind.yaml"
            preview = self.call(
                "eval", "--experiment", name, *common, "--profile", "48gb"
            )
            self.assertIn("--time=60", preview)
            self.assertIn("--mem=64G", preview)
            self.assertIn("GPU_MEM:48GB|GPU_MEM:80GB|GPU_MEM:141GB", preview)
            name = "sherlock_gemma4_26b.yaml"
            with self.assertRaises(SystemExit):
                self.call("eval", "--experiment", name, *common, "--profile", "48gb")
            preview = self.call(
                "eval", "--experiment", name, *common, "--profile", "80gb"
            )
            self.assertIn("--time=360", preview)
            self.assertIn("--mem=96G", preview)
            self.assertIn("GPU_MEM:80GB|GPU_MEM:141GB", preview)
        for name in (
            "sherlock_sds_qwen35_27b.yaml",
            "sherlock_sds_gemma4_31b.yaml",
        ):
            with self.assertRaises(SystemExit):
                self.call("eval", "--experiment", name, *common, "--profile", "48gb")
            preview = self.call(
                "eval", "--experiment", name, *common, "--profile", "80gb"
            )
            self.assertIn("--time=360", preview)
            self.assertIn("--mem=96G", preview)
            self.assertIn("GPU_MEM:80GB|GPU_MEM:141GB", preview)
            self.assertIn("scripts/analysis/sds_pairs.py", preview)
            self.assertIn(
                "v1/corpus/same-different-selection/same-different-selection-item-bank.csv",
                preview,
            )

    def test_ministral_setup_and_pilot(self):
        self.call("setup", "--ministral", "--submit")
        path, *args = self.commands[0]
        self.assertEqual(args[-1], "ministral")
        self.assertTrue((Path(path) / "requirements-ministral.txt").is_file())
        self.assertTrue((Path(path) / "configs/models/ministral.yaml").is_file())
        self.assertTrue((Path(path) / "src/levante_bench/models/ministral.py").is_file())
        with self.assertRaises(SystemExit):
            self.call("probe", "--ministral")

    def test_ministral_split_runs(self):
        with patch.object(launch, "assets", return_value=(self.scratch, {})):
            preview = self.call(
                "eval", "--env", "33", "--version", "v1", "--profile", "16gb",
                "--experiment", "ministral.yaml", "--split-runs",
            )
        self.assertIn("--array=1-10", preview)
        self.assertIn("--time=60 ", preview)
        self.assertNotIn("GPU_CC:7.0", preview)
        args = ("eval", "--env", "33", "--version", "v1", "--experiment",
                "ministral_14b.yaml", "--split-runs")
        with self.assertRaises(SystemExit):
            self.call(*args, "--profile", "16gb")
        with patch.object(launch, "assets", return_value=(self.scratch, {})):
            preview = self.call(*args, "--profile", "48gb")
        for flag in ("--array=1-10", "--time=60 ", "--mem=64G", "GPU_MEM:48GB"):
            self.assertIn(flag, preview)
        args8 = ("eval", "--env", "33", "--version", "v1", "--experiment",
                 "ministral_8b.yaml", "--split-runs")
        with self.assertRaises(SystemExit):
            self.call(*args8, "--profile", "48gb")
        with patch.object(launch, "assets", return_value=(self.scratch, {})):
            preview = self.call(*args8, "--profile", "16gb")
        for flag in ("--array=1-10", "--time=60 ", "--mem=64G", "GPU_MEM:40GB"):
            self.assertIn(flag, preview)
        self.assertNotIn("GPU_MEM:16GB", preview)
        self.assertNotIn("GPU_CC:7.0", preview)
        with patch.object(launch, "assets", return_value=(self.scratch, {})):
            preview = self.call(
                "eval", "--env", "33", "--version", "v1", "--profile", "16gb",
                "--experiment", "ministral_3b_baseline.yaml",
            )
        self.assertIn("--time=60 ", preview)
        self.assertNotIn("--array=", preview)
        with self.assertRaises(SystemExit):
            self.call(
                "eval", "--env", "33", "--version", "v1", "--profile", "16gb",
                "--experiment", "ministral_14b_baseline.yaml",
            )
        with patch.object(launch, "assets", return_value=(self.scratch, {})):
            preview = self.call(
                "eval", "--env", "33", "--version", "v1", "--profile", "16gb",
                "--experiment", "ministral_3b_forced.yaml",
            )
        self.assertIn("--time=60 ", preview)
        self.assertNotIn("--array=", preview)
        with self.assertRaises(SystemExit):
            self.call(
                "eval", "--env", "33", "--version", "v1", "--profile", "16gb",
                "--experiment", "ministral_14b_forced.yaml",
            )
        with patch.object(launch, "assets", return_value=(self.scratch, {})):
            preview = self.call(
                "eval", "--env", "33", "--version", "v1", "--profile", "16gb",
                "--experiment", "ministral_8b_forced.yaml",
            )
        self.assertIn("--time=60 ", preview)
        self.assertIn("--mem=64G", preview)
        self.assertIn("GPU_MEM:40GB", preview)
        self.assertNotIn("--array=", preview)
        with self.assertRaises(SystemExit):
            self.call(
                "eval", "--env", "33", "--version", "v1", "--profile", "48gb",
                "--experiment", "ministral_8b_forced.yaml",
            )
        with patch.object(launch, "assets", return_value=(self.scratch, {
            "manifest.csv": "a",
            "v1/translations/item-bank-translations.csv": "b",
            "v1/visual/vocab/a.webp": "c",
            "v1/visual/same-different-selection/x.webp": "d",
        })):
            preview = self.call(
                "eval", "--env", "33", "--version", "v1", "--profile", "48gb",
                "--experiment", "ministral_14b_es.yaml", "--split-runs",
            )
        self.assertIn("--array=1-10", preview)
        self.assertIn("v1/translations/item-bank-translations.csv", preview)
        self.assertNotIn("same-different-selection", preview)

    def test_failed_transfer_never_submits(self):
        with (
            patch.object(launch, "upload", side_effect=OSError("transfer")),
            self.assertRaises(OSError),
        ):
            self.call("setup", "--submit")
        self.assertFalse(self.commands)


if __name__ == "__main__":
    unittest.main()
