"""EgmaMath dataset. Context: optional image, options: text."""

import csv
import os
import re

from pathlib import Path

import pandas as pd

from levante_bench.data.datasets import VLMDataset
from levante_bench.prompts import render_prompt_template_for_row
from levante_bench.tasks.registry import register_task
from levante_bench.tasks.image_index import build_image_index
from levante_bench.tasks.option_order import (
    derive_true_random_item_seed,
    deterministic_option_order,
)

LABELS = ["A", "B", "C", "D"]
# Exact match for a counted integer: any parsed value within 0.5 of the target.
COUNTING_TOLERANCE = 0.5
_ALL_MATH_FIXES = frozenset({"ns_id", "counting", "ns_comp", "spell", "i18n"})
_LEGACY_PROMPTS = {
    ("counting", "en"): "<prompt_image> How many <prompt_phrase> is this? Answer with only a numeral.",
    ("counting", "de"): "<prompt_image> Wie viele <prompt_phrase> sind das? Antworte nur mit einer Zahl.",
    ("counting", "es"): "<prompt_image> ¿Cuántos <prompt_phrase> hay? Responde solo con un número.",
    ("non-symbolic number comparison", "en"): (
        "Which image has more <prompt_phrase>? Answer with A or B. A: <option1>; B: <option2>"
    ),
    ("non-symbolic number comparison", "de"): (
        "Welches Bild hat mehr <prompt_phrase>? Antworte mit A oder B. A: <option1>; B: <option2>"
    ),
    ("non-symbolic number comparison", "es"): (
        "¿Cuál imagen tiene más <prompt_phrase>? Responde con A o B. A: <option1>; B: <option2>"
    ),
    ("non-symbolic number identification", "en"): (
        "Choose the image that shows <prompt_phrase>. Answer with A, B, or C. "
        "A: <image1>; B: <image2>; C: <image3>"
    ),
    ("non-symbolic number identification", "de"): (
        "Wahle das Bild, das <prompt_phrase> zeigt. Antworte mit A, B oder C. "
        "A: <image1>; B: <image2>; C: <image3>"
    ),
    ("non-symbolic number identification", "es"): (
        "Escoge la imagen que muestra <prompt_phrase>. Responde con A, B o C. "
        "A: <image1>; B: <image2>; C: <image3>"
    ),
}
_NS_IMAGE_TRIAL_TYPES = {
    "non-symbolic number identification",
    "non-symbolic number comparison",
}
_NOUNS = {
    "de": {
        "apple": "Apfel",
        "apples": "Äpfel",
        "car": "Auto",
        "cars": "Autos",
    },
    "es": {
        "apple": "manzana",
        "apples": "manzanas",
        "car": "carro",
        "cars": "carros",
    },
}
_EN_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_EN_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
_DE_ONES = (
    "null",
    "eins",
    "zwei",
    "drei",
    "vier",
    "fünf",
    "sechs",
    "sieben",
    "acht",
    "neun",
    "zehn",
    "elf",
    "zwölf",
    "dreizehn",
    "vierzehn",
    "fünfzehn",
    "sechzehn",
    "siebzehn",
    "achtzehn",
    "neunzehn",
)
_DE_TENS = (
    "",
    "",
    "zwanzig",
    "dreißig",
    "vierzig",
    "fünfzig",
    "sechzig",
    "siebzig",
    "achtzig",
    "neunzig",
)
_ES_ONES = (
    "cero",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "dieciséis",
    "diecisiete",
    "dieciocho",
    "diecinueve",
)
_ES_TENS = (
    "",
    "",
    "veinte",
    "treinta",
    "cuarenta",
    "cincuenta",
    "sesenta",
    "setenta",
    "ochenta",
    "noventa",
)
_ES_HUNDREDS = (
    "",
    "ciento",
    "doscientos",
    "trescientos",
    "cuatrocientos",
    "quinientos",
    "seiscientos",
    "setecientos",
    "ochocientos",
    "novecientos",
)
NUMBERLINE_CORPUS_INSTRUCTION = (
    "Here is a number line. "
    "You can move the slider forward and backward along the line. "
    "Move the slider so it is in the right place to show where the number would fit. "
    "Make sure you look at the numbers at each end when deciding where to move the slider."
)


def _is_numberline_trial(trial_type: str) -> bool:
    return "number line" in trial_type.strip().lower()


def _is_numberline_slider_trial(trial_type: str) -> bool:
    return "number line slider" in trial_type.strip().lower()


def _numberline_instruction() -> str:
    return (
        f"{NUMBERLINE_CORPUS_INSTRUCTION} "
        "For this item, do not move a slider. Choose the number that is marked on the number line."
    )


def _numberline_slider_instruction(target_value: str) -> str:
    return (
        f"{NUMBERLINE_CORPUS_INSTRUCTION} "
        f"The target number is {target_value}. "
        "Compute the relative slider position using position = (target - left_endpoint) / (right_endpoint - left_endpoint). "
        "Anchors: left endpoint -> 0.00, right endpoint -> 1.00, midpoint -> 0.50. "
        "Use 0.50 only when the target is exactly at the midpoint between the endpoints. "
        "Return only one decimal number between 0 and 1 representing the slider position. "
        "Do not return JSON, labels, or extra words."
    )


def enabled_math_fixes() -> frozenset[str]:
    """Return the math fixes named by LEVANTE_MATH_FIXES.

    Default is every fix. Use ``none`` for the original prompts, or a
    comma-separated list such as ``ns_id,counting``.
    """
    raw = os.environ.get("LEVANTE_MATH_FIXES", "all").strip().lower()
    if raw in {"", "all", "1", "true", "yes", "on"}:
        return _ALL_MATH_FIXES
    if raw in {"none", "off", "0", "false", "no"}:
        return frozenset()
    chosen = {part.strip() for part in raw.split(",") if part.strip()}
    unknown = chosen - _ALL_MATH_FIXES
    if unknown:
        raise ValueError(
            "Unknown LEVANTE_MATH_FIXES value(s): " + ", ".join(sorted(unknown))
        )
    return frozenset(chosen)


def _prompt_language_key(language: str) -> str:
    return (language or "en").split("-", 1)[0]


def _legacy_prompt(trial_type: str, language: str) -> str | None:
    return _LEGACY_PROMPTS.get((_trial_type_key(trial_type), _prompt_language_key(language)))


def _without_german_umlauts(prompt: str) -> str:
    return (
        prompt.replace("Wähle", "Wahle")
        .replace("wähle", "wahle")
        .replace("Lücke", "Lucke")
        .replace("größer", "grosser")
    )


def _trial_type_key(trial_type: str) -> str:
    return trial_type.strip().lower()


def _is_counting_trial(trial_type: str) -> bool:
    return _trial_type_key(trial_type) == "counting"


def _is_ns_image_trial(trial_type: str) -> bool:
    return _trial_type_key(trial_type) in _NS_IMAGE_TRIAL_TYPES


def _count_from_image_name(name: str) -> int | None:
    match = re.match(r"^(\d+)", str(name).strip())
    if not match:
        return None
    return int(match.group(1))


def _spell_under_100(n: int, ones: tuple[str, ...], tens: tuple[str, ...], joiner: str) -> str:
    if n < 20:
        return ones[n]
    ten, one = divmod(n, 10)
    if one == 0:
        return tens[ten]
    if joiner == "und":
        one_word = "ein" if one == 1 else ones[one]
        return f"{one_word}und{tens[ten]}"
    if joiner == "y" and ten == 2:
        return f"veinti{ones[one]}"
    return f"{tens[ten]} {joiner} {ones[one]}"


def spell_number(value: object, language: str = "en") -> str:
    """Spell a whole number for number-identification prompts."""
    text = str(value).strip()
    if not re.fullmatch(r"\d+", text):
        return text
    n = int(text)
    lang = (language or "en").split("-", 1)[0]
    if n > 999:
        return text

    if lang == "de":
        if n < 100:
            return _spell_under_100(n, _DE_ONES, _DE_TENS, "und")
        hundreds, rest = divmod(n, 100)
        prefix = "ein" if hundreds == 1 else _DE_ONES[hundreds]
        head = f"{prefix}hundert"
        return head if rest == 0 else f"{head}{_spell_under_100(rest, _DE_ONES, _DE_TENS, 'und')}"

    if lang == "es":
        if n < 100:
            if 20 < n < 30:
                veinti = {
                    1: "veintiuno",
                    2: "veintidós",
                    3: "veintitrés",
                    6: "veintiséis",
                }
                return veinti.get(n - 20, f"veinti{_ES_ONES[n - 20]}")
            return _spell_under_100(n, _ES_ONES, _ES_TENS, "y")
        if n == 100:
            return "cien"
        hundreds, rest = divmod(n, 100)
        head = _ES_HUNDREDS[hundreds]
        return head if rest == 0 else f"{head} {spell_number(rest, 'es')}"

    if n < 100:
        if n < 20:
            return _EN_ONES[n]
        ten, one = divmod(n, 10)
        return _EN_TENS[ten] if one == 0 else f"{_EN_TENS[ten]}-{_EN_ONES[one]}"
    hundreds, rest = divmod(n, 100)
    head = f"{_EN_ONES[hundreds]} hundred"
    return head if rest == 0 else f"{head} {spell_number(rest, 'en')}"


def localize_math_phrase(phrase: object, language: str = "en") -> str:
    """Translate apple/car nouns used in counting and non-symbolic items."""
    text = str(phrase or "").strip()
    lang = (language or "en").split("-", 1)[0]
    nouns = _NOUNS.get(lang)
    if not text or not nouns:
        return text
    match = re.fullmatch(r"(\d+)\s+(apple|apples|car|cars)", text, flags=re.IGNORECASE)
    if match:
        return f"{match.group(1)} {nouns[match.group(2).lower()]}"
    return nouns.get(text.lower(), text)


def _trim_ns_identification_prompt(prompt: str, n_options: int) -> str:
    """Drop the unused third card when an item has only two options."""
    if n_options != 2:
        return prompt
    prompt = prompt.replace("A, B, or C", "A or B")
    prompt = prompt.replace("A, B oder C", "A oder B")
    prompt = prompt.replace("A, B o C", "A o B")
    return re.sub(r";\s*C:\s*<image3>", "", prompt)


def _fix_spanish_counting_gender(prompt: str, phrase: str) -> str:
    if "manzana" in phrase:
        return prompt.replace("¿Cuántos ", "¿Cuántas ")
    return prompt


def _format_mcq_options(options: list[str]) -> str:
    lines: list[str] = []
    for i, option in enumerate(options):
        if i >= len(LABELS):
            break
        lines.append(f"{LABELS[i]}) {option}")
    return "\n".join(lines)


def _parse_slider_max(item_text: str) -> float | None:
    parts = [p.strip() for p in str(item_text).split(",") if p.strip()]
    if len(parts) < 2:
        return None
    try:
        return float(parts[1])
    except ValueError:
        return None


def _parse_slider_min(item_text: str) -> float | None:
    parts = [p.strip() for p in str(item_text).split(",") if p.strip()]
    if len(parts) < 2:
        return None
    try:
        return float(parts[0])
    except ValueError:
        return None


@register_task("egma-math")
class EgmaMathDataset(VLMDataset):
    """Reads egma-math trials from manifest.csv with text answer choices."""

    def __init__(self, task_def, version, data_root=None):
        super().__init__(task_def=task_def, version=version, data_root=data_root)
        self.manifest = self._load_manifest()
        self.image_dir = self.data_root / "assets" / self.version / "visual" / "egma-math"
        self.image_index = self._build_combined_image_index()
        self.item_id_by_uid = self._build_item_id_map()

    def _build_combined_image_index(self) -> dict[str, Path]:
        index: dict[str, Path] = {}
        if self.image_dir.exists():
            index.update(build_image_index(self.image_dir))

        # Optional shared graphics bundle for number line items.
        project_root = Path(self.data_root).parent
        extra_dirs = [
            Path(self.data_root) / "assets" / "additional_images" / "numberline-graphics" / "egma-math",
            Path(self.data_root) / "assets" / "additional_images" / "numberline_graphics" / "egma-math",
            project_root / "local_data" / "numberline-graphics" / "egma-math",
            project_root / "local_data" / "numberline_graphics" / "egma-math",
        ]
        for d in extra_dirs:
            if d.exists():
                index.update(build_image_index(d))
        return index

    def _build_item_id_map(self) -> dict[str, str]:
        corpus_file = str(self.task_def.corpus_file or "math-item-bank.csv")
        path = (
            Path(self.data_root)
            / "assets"
            / self.version
            / "corpus"
            / "egma-math"
            / corpus_file
        )
        if not path.exists():
            return {}
        out: dict[str, str] = {}
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                uid = str(row.get("item_uid", "")).strip()
                iid = str(row.get("item_id", "")).strip()
                if uid and iid:
                    out[uid] = iid
        return out

    def _numberline_image_candidates(self, item_uid: str, item_id: str | None = None) -> list[str]:
        candidates = [item_uid]
        m = re.match(r"^math_(line|slider)_(.+)$", item_uid)
        if m:
            suffix = m.group(2)
            kind = m.group(1)
            other_kind = "slider" if kind == "line" else "line"
            suffix_hyphen = suffix.replace("_", "-")
            candidates.extend(
                [
                    # math_* forms
                    f"math_{kind}_{suffix}",
                    f"math_{other_kind}_{suffix}",
                    f"math-{kind}-{suffix_hyphen}",
                    f"math-{other_kind}-{suffix_hyphen}",
                    # bare kind forms
                    f"{kind}_{suffix}",
                    f"{other_kind}_{suffix}",
                    f"{kind}-{suffix_hyphen}",
                    f"{other_kind}-{suffix_hyphen}",
                    # raw suffix
                    suffix,
                    suffix_hyphen,
                ]
            )

            # Handle decimal-style suffixes like 045_1 => 0-45-1.
            dm = re.match(r"^0([0-9]+)_1$", suffix)
            if dm:
                frac = dm.group(1).lstrip("0") or "0"
                candidates.extend(
                    [
                        f"{kind}-0-{frac}-1",
                        f"{other_kind}-0-{frac}-1",
                        f"math-{kind}-0-{frac}-1",
                        f"math-{other_kind}-0-{frac}-1",
                        f"math_{kind}_0{frac}_1",
                        f"math_{other_kind}_0{frac}_1",
                    ]
                )

        # Also derive from corpus item_id if available (e.g., line2num-639-1000).
        if item_id:
            candidates.extend([item_id, item_id.replace(".", "_"), item_id.replace(".", "-")])
            im = re.match(r"^(?:line2num|slider)-(.+)-([0-9]+)$", item_id)
            if im:
                value = im.group(1)
                scale = im.group(2)
                value_clean = value.replace(".", "")
                candidates.extend(
                    [
                        f"math_line_{value_clean}_{scale}",
                        f"math_slider_{value_clean}_{scale}",
                        f"line-{value}-{scale}",
                        f"slider-{value}-{scale}",
                        f"line-{value_clean}-{scale}",
                        f"slider-{value_clean}-{scale}",
                    ]
                )

        # Asset bundle often prefixes filenames with task slug.
        prefixed = []
        for c in candidates:
            prefixed.append(f"egma-math-{c}")
            prefixed.append(f"egma_math-{c}")
        candidates.extend(prefixed)
        return candidates

    def _resolve_prompt_image(self, row: pd.Series, is_numberline: bool) -> Path | None:
        prompt_image = str(row.get("prompt_image", "NA")).strip()
        invalid = {"", "NA", "nan", "TODO"}
        if prompt_image not in invalid:
            path = self.image_index.get(prompt_image)
            if path is not None:
                return path

        if is_numberline:
            item_uid = str(row.get("item_uid", "")).strip()
            item_id = self.item_id_by_uid.get(item_uid)
            for key in self._numberline_image_candidates(item_uid, item_id=item_id):
                path = self.image_index.get(key)
                if path is not None:
                    return path
        return None

    def _load_manifest(self) -> pd.DataFrame:
        """Load and filter manifest rows for egma-math task."""
        manifest_path = self.data_root / "assets" / "manifest.csv"
        df = pd.read_csv(manifest_path)
        df = df[df["task"] == "egma-math"]
        include_numberline = bool(getattr(self.task_def, "include_numberline", False))
        if not include_numberline:
            # Number line items are optional in runner path; default remains excluded.
            df = df[~df["trial_type"].astype(str).str.contains("Number Line", case=False, na=False)]
        return df.reset_index(drop=True)

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        row = self.manifest.iloc[idx]
        trial_type = str(row.get("trial_type", "")).strip()
        is_numberline = _is_numberline_trial(trial_type)
        is_numberline_slider = _is_numberline_slider_trial(trial_type)
        include_numberline = bool(getattr(self.task_def, "include_numberline", False))

        answer = str(row["answer"]).strip()
        alternatives = str(row["response_alternatives"] or "").split(",")
        alternatives = [a.strip() for a in alternatives if a.strip()]
        all_options: list[str] = []
        correct_label = ""
        option_order_seed = ""
        if not (is_numberline_slider and include_numberline):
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

        # Build prompt from template.
        # Most items use <optionX> placeholders and substitute option text.
        # Non-symbolic items keep <imageX> placeholders and attach card pictures.
        # Some rows also include <prompt_image> (context image), which we convert to <image0>.
        fixes = enabled_math_fixes()
        raw_phrase = row.get("prompt_phrase")
        if _trial_type_key(trial_type) == "number identification":
            if "spell" in fixes:
                prompt_phrase_s = spell_number(raw_phrase, self.prompt_language)
            else:
                prompt_phrase_s = self.translate_text(raw_phrase) or str(raw_phrase or "")
        else:
            base_phrase = self.translate_text(raw_phrase) or raw_phrase
            prompt_phrase_s = (
                localize_math_phrase(base_phrase, self.prompt_language)
                if "i18n" in fixes
                else str(base_phrase or "")
            )
        prompt = render_prompt_template_for_row(
            "egma-math",
            row,
            prompt_language=self.prompt_language,
        ).strip()
        type_key = _trial_type_key(trial_type)
        if type_key == "counting" and "counting" not in fixes:
            prompt = _legacy_prompt(trial_type, self.prompt_language) or prompt
        elif type_key == "non-symbolic number comparison" and "ns_comp" not in fixes:
            prompt = _legacy_prompt(trial_type, self.prompt_language) or prompt
        elif type_key == "non-symbolic number identification" and "ns_id" not in fixes:
            prompt = _legacy_prompt(trial_type, self.prompt_language) or prompt
        if not prompt:
            prompt = self.translate_text(row.get("prompt", "")).strip()

        context_image_paths = []
        if is_numberline and include_numberline:
            path = self._resolve_prompt_image(row=row, is_numberline=True)
            if path is not None:
                if "<prompt_image>" in prompt:
                    prompt = prompt.replace("<prompt_image>", "<image0>")
                else:
                    prompt = f"<image0>\n{prompt}"
                context_image_paths.append(str(path))
            elif "<prompt_image>" in prompt:
                prompt = prompt.replace("<prompt_image>", "")
        elif "<prompt_image>" in prompt:
            path = self._resolve_prompt_image(row=row, is_numberline=False)
            if path is not None:
                prompt = prompt.replace("<prompt_image>", "<image0>")
                context_image_paths.append(str(path))
            else:
                prompt_image = str(row.get("prompt_image", "NA")).strip()
                raise FileNotFoundError(
                    f"Prompt image not found for '{prompt_image}' in {self.image_dir} "
                    f"(trial {row['item_uid']})"
                )

        if is_numberline and include_numberline:
            if is_numberline_slider:
                prompt = _numberline_slider_instruction(answer)
                if context_image_paths:
                    prompt = f"<image0>\n{prompt}"
            else:
                # For number-line 4AFC, avoid semicolon-inline option formatting
                # and enforce an explicit final answer letter to reduce label bias.
                option_block = _format_mcq_options(all_options)
                prompt = (
                    f"{_numberline_instruction()}\n"
                    "<image0>\n"
                    "Which option matches the marked value on the number line?\n"
                    f"{option_block}\n"
                    "Respond with exactly one letter: A, B, C, or D."
                )

        prompt = prompt.replace("<prompt_phrase>", prompt_phrase_s)
        if (
            "i18n" in fixes
            and self.prompt_language.split("-", 1)[0] == "es"
            and _trial_type_key(trial_type) in {"counting", "counting afc"}
        ):
            prompt = _fix_spanish_counting_gender(prompt, prompt_phrase_s)
        if "i18n" not in fixes and _prompt_language_key(self.prompt_language) == "de":
            prompt = _without_german_umlauts(prompt)

        option_image_paths: list[str] = []
        option_type = "text"
        send_ns_images = (
            (_trial_type_key(trial_type) == "non-symbolic number identification" and "ns_id" in fixes)
            or (_trial_type_key(trial_type) == "non-symbolic number comparison" and "ns_comp" in fixes)
        )
        if send_ns_images:
            if _trial_type_key(trial_type) == "non-symbolic number identification":
                prompt = _trim_ns_identification_prompt(prompt, len(all_options))
            for option in all_options:
                path = self.image_index.get(str(option).strip())
                if path is None:
                    raise FileNotFoundError(
                        f"Option image not found for '{option}' in {self.image_dir} "
                        f"(trial {row['item_uid']})"
                    )
                option_image_paths.append(str(path))
            option_type = "image"
        else:
            for i, option in enumerate(all_options, start=1):
                prompt = prompt.replace(f"<option{i}>", str(option))

        trial: dict = {
            "trial_id": row["item_uid"],
            "item_uid": row["item_uid"],
            "trial_type": trial_type,
            "prompt": prompt,
            "options": all_options,
            "option_labels": LABELS[: len(all_options)],
            "correct_label": correct_label,
            "option_order_seed": option_order_seed,
            "context_image_paths": context_image_paths,
            "option_image_paths": option_image_paths,
            "context_type": "image" if context_image_paths else "none",
            "option_type": option_type,
            "chance_level": row.get("chance_level"),
        }

        if _is_counting_trial(trial_type) and "counting" in fixes:
            target = _count_from_image_name(str(row.get("prompt_image", "")))
            if target is None:
                target = _count_from_image_name(str(row.get("item", "")))
            if target is None:
                raise ValueError(
                    f"Could not read the count for counting trial {row['item_uid']}"
                )
            trial.update(
                {
                    "answer_format": "numeric",
                    "target_value": float(target),
                    "slider_tolerance": COUNTING_TOLERANCE,
                }
            )

        if is_numberline_slider and include_numberline:
            slider_max = _parse_slider_max(row.get("item", ""))
            slider_min = _parse_slider_min(row.get("item", ""))
            target = float(answer)
            if slider_max is not None and slider_min is not None and slider_max > slider_min:
                # Core-tasks parity: abs(response - target) / max < 0.05
                tolerance = 0.05 * slider_max
                trial.update(
                    {
                        "answer_format": "slider_position",
                        "slider_min": slider_min,
                        "slider_max": slider_max,
                        "target_value": target,
                        "slider_tolerance": tolerance,
                    }
                )

        return trial
