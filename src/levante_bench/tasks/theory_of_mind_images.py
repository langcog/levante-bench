"""Stories dataset that sends the scene pictures children see.

The paper ``theory-of-mind`` adapter sends only the answer pictures. This
separate task keeps that path unchanged and adds each story-scene image in
the order children saw it, interleaved with the matching story line.
"""

from pathlib import Path

import pandas as pd

from levante_bench.data.datasets import VLMDataset
from levante_bench.prompts import render_prompt_template
from levante_bench.tasks.image_index import build_image_index
from levante_bench.tasks.option_order import (
    derive_true_random_item_seed,
    deterministic_option_order,
)
from levante_bench.tasks.registry import register_task

LABELS = ["A", "B", "C", "D"]
_SKIP_CONTEXT_ITEM_IDS = {"ToM-intro", "ToM-transition"}
_TASK_ID = "theory-of-mind-images"


def _nonempty(value: object) -> str:
    text = str(value or "").strip()
    if text.lower() in {"", "nan", "na", "none", "todo"}:
        return ""
    return text


@register_task(_TASK_ID)
class TheoryOfMindImagesDataset(VLMDataset):
    """Reads Stories trials and attaches scene pictures plus answer pictures."""

    def __init__(self, task_def, version, data_root=None):
        super().__init__(task_def=task_def, version=version, data_root=data_root)
        self.manifest = self._load_manifest()
        self.image_dir = self.data_root / "assets" / self.version / "visual" / "theory-of-mind"
        self.image_index = build_image_index(self.image_dir)
        self.story_items, self.story_items_by_question = self._load_story_items()

    def _load_manifest(self) -> pd.DataFrame:
        manifest_path = self.data_root / "assets" / "manifest.csv"
        df = pd.read_csv(manifest_path)
        df = df[df["task"] == "theory-of-mind"]
        return df.reset_index(drop=True)

    def _corpus_path(self) -> Path:
        corpus_file = self.task_def.corpus_file or "theory-of-mind-item-bank.csv"
        return (
            Path(self.data_root)
            / "assets"
            / self.version
            / "corpus"
            / "theory-of-mind"
            / str(corpus_file)
        )

    def _load_story_items(
        self,
    ) -> tuple[dict[str, dict[str, object]], dict[tuple[str, str, str], dict[str, object]]]:
        """Map each test item to the story beats children had already seen.

        A few corpus rows reuse an item_uid. The manifest disambiguates those
        with a suffix, so unmatched rows are also keyed by question, scene, and
        answer.
        """
        path = self._corpus_path()
        if not path.exists():
            raise FileNotFoundError(f"Stories corpus not found: {path}")

        df = pd.read_csv(path, dtype=str).fillna("")
        story_items: dict[str, dict[str, object]] = {}
        story_items_by_question: dict[tuple[str, str, str], dict[str, object]] = {}
        uid_counts: dict[str, int] = {}
        current_block = None
        beats: list[dict[str, str]] = []
        pending: list[tuple[str, dict[str, object]]] = []

        for _, row in df.iterrows():
            block = str(row.get("block_index", "")).strip()
            if block != current_block:
                current_block = block
                beats = []

            stage = str(row.get("assessment_stage", "")).strip().lower()
            item_id = str(row.get("item_id", "")).strip()
            prompt = str(row.get("prompt", "")).strip()
            item = _nonempty(row.get("item", ""))
            if stage == "instructions":
                if prompt and item_id not in _SKIP_CONTEXT_ITEM_IDS:
                    beats.append({"item_id": item_id, "prompt": prompt, "item": item})
                continue

            if stage != "test_response":
                continue

            item_uid = str(row.get("item_uid", "")).strip()
            answer = str(row.get("answer", "")).strip()
            if not prompt:
                continue
            record = {
                "beats": list(beats),
                "question_item_id": item_id,
                "question": prompt,
                "question_item": item,
            }
            pending.append((item_uid, record))
            if item_uid:
                uid_counts[item_uid] = uid_counts.get(item_uid, 0) + 1
            story_items_by_question[(prompt, item, answer)] = record

        for item_uid, record in pending:
            if item_uid and uid_counts.get(item_uid, 0) == 1:
                story_items[item_uid] = record

        return story_items, story_items_by_question

    def _localized_item_text(self, item_id: object, fallback_text: object) -> str:
        return self.translate_item(item_id, fallback_text) or self._to_text(fallback_text)

    def _resolve_image(self, name: str, trial_id: str) -> Path:
        path = self.image_index.get(name)
        if path is None:
            raise FileNotFoundError(
                f"Image not found for '{name}' in {self.image_dir} (trial {trial_id})"
            )
        return path

    def _answer_options(self, n_options: int, first_image_index: int) -> str:
        prefix = render_prompt_template(
            _TASK_ID,
            f"answer_prefix.{n_options}",
            prompt_language=self.prompt_language,
        )
        labeled = "; ".join(
            f"{LABELS[i]}: <image{first_image_index + i}>" for i in range(n_options)
        )
        return f"{prefix} {labeled}"

    def _build_prompt_and_scenes(
        self, row: pd.Series, n_options: int
    ) -> tuple[str, list[str]]:
        item_uid = str(row["item_uid"]).strip()
        story = self.story_items.get(item_uid)
        if not story:
            story = self.story_items_by_question.get(
                (
                    str(row.get("prompt", "")).strip(),
                    _nonempty(row.get("item", "")),
                    str(row.get("answer", "")).strip(),
                )
            )
        if not story:
            raise KeyError(f"No Stories scene sequence for {item_uid}")

        parts: list[str] = []
        scene_paths: list[str] = []
        last_item = ""

        def add_scene(image_name: str) -> None:
            nonlocal last_item
            if not image_name or image_name == last_item:
                return
            path = self._resolve_image(image_name, item_uid)
            parts.append(f"<image{len(scene_paths)}>")
            scene_paths.append(str(path))
            last_item = image_name

        for beat in story.get("beats", []):
            add_scene(str(beat.get("item", "")))
            text = self._localized_item_text(beat.get("item_id", ""), beat.get("prompt", ""))
            if text:
                parts.append(text)

        add_scene(str(story.get("question_item", "")))
        question = self._localized_item_text(
            story.get("question_item_id", ""),
            story.get("question", row.get("prompt", "")),
        )
        if question:
            parts.append(question)
        parts.append(self._answer_options(n_options, first_image_index=len(scene_paths)))
        return " ".join(parts).strip(), scene_paths

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        row = self.manifest.iloc[idx]

        answer = row["answer"]
        alternatives = str(row["response_alternatives"]).split(",")
        item_uid = str(row["item_uid"]).strip()
        true_random = bool(getattr(self.task_def, "true_random_option_order", False))
        run_seed = getattr(self.task_def, "option_order_run_seed", None)
        true_random_seed = (
            derive_true_random_item_seed(run_seed=int(run_seed), item_key=item_uid)
            if true_random and run_seed is not None
            else None
        )
        all_options, correct_label, option_order_seed = deterministic_option_order(
            answer=answer,
            alternatives=alternatives,
            seed_value=row["item_uid"],
            option_labels=LABELS,
            true_random=true_random,
            true_random_seed=true_random_seed,
        )

        option_image_paths = []
        for option in all_options:
            option_image_paths.append(str(self._resolve_image(str(option).strip(), item_uid)))

        prompt, context_image_paths = self._build_prompt_and_scenes(
            row, n_options=len(all_options)
        )

        return {
            "trial_id": row["item_uid"],
            "item_uid": row["item_uid"],
            "prompt": prompt,
            "options": all_options,
            "option_labels": LABELS[: len(all_options)],
            "correct_label": correct_label,
            "option_order_seed": option_order_seed,
            "context_image_paths": context_image_paths,
            "option_image_paths": option_image_paths,
            "context_type": "multi_image" if context_image_paths else "none",
            "option_type": "image",
        }
