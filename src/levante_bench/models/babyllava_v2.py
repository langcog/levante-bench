"""BabyLLaVA-V2: the BabyVLM-V2 "baby model" trained from scratch on SAYCam.

Paper: https://arxiv.org/abs/2512.10932
Code:  https://github.com/ShawnKing98/BabyLLaVA-V2

The authors' `llava` fork is not pip-installable alongside LLaVA-NeXT (same
package name), so put a clone of it first on PYTHONPATH and run inside
`.venv-aquila`. See docs/environment-split.md.
"""

import re

import torch

from levante_bench.models._common import DTYPE_MAP, load_pil_images
from levante_bench.models.base import VLMModel
from levante_bench.models.registry import register

IMAGE_TOKEN = "<image>"
# The published repo also holds ~16 GB of optimizer state that inference does not need.
_CHECKPOINT_FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]


@register("babyllava_v2_native")
@register("babyllava_v2")
class BabyLLaVAV2Model(VLMModel):
    """BabyLLaVA-V2 via the authors' LLaVA fork."""

    def __init__(
        self,
        model_name: str = "wsashawn/babyllava_v2_instruction_ft",
        device: str = "cpu",
        dtype: str = "float16",
        conv_template: str = "baby_v1",
        native_prompt: bool = False,
    ) -> None:
        super().__init__(model_name=model_name, device=device)
        self.dtype = torch.float32 if device == "cpu" else DTYPE_MAP.get(dtype, torch.float16)
        self.conv_template = conv_template
        self.native_prompt = native_prompt
        self.tokenizer = None
        self.image_processor = None

    def load(self) -> None:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        try:
            from llava.conversation import conv_templates
            from llava.model import LlavaConfig, LlavaLlamaForCausalLM
        except Exception as exc:
            raise RuntimeError(
                "BabyLLaVA-V2 requires the authors' LLaVA fork on PYTHONPATH: "
                "git clone https://github.com/ShawnKing98/BabyLLaVA-V2"
            ) from exc
        if self.conv_template not in conv_templates:
            raise RuntimeError(
                f"`llava` has no '{self.conv_template}' conversation template, so it is not "
                "the BabyLLaVA-V2 fork. Put the BabyLLaVA-V2 clone first on PYTHONPATH."
            )

        model_path = snapshot_download(self.model_name, allow_patterns=_CHECKPOINT_FILES)
        config = LlavaConfig.from_pretrained(model_path)
        # The published config points at a private path for the vision tower.
        # Build an uninitialised ViT instead; its weights are in the checkpoint.
        config.mm_vision_tower = "vit_scratch"
        model, info = LlavaLlamaForCausalLM.from_pretrained(
            model_path, config=config, torch_dtype=self.dtype, output_loading_info=True
        )
        if info["missing_keys"]:
            raise RuntimeError(
                f"{self.model_name}: {len(info['missing_keys'])} weights missing from the "
                f"checkpoint, e.g. {info['missing_keys'][:3]}"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = model.to(self.device).eval()
        self.image_processor = self.model.get_vision_tower().image_processor

    def _prepare_trial_inputs(self, trial: dict) -> tuple[str, str, list[str], int]:
        prompt, answer_format, image_paths, max_new_tokens = super()._prepare_trial_inputs(trial)
        phrase = re.search(r'"(.+)"', str(trial.get("prompt", "")))
        if (
            self.native_prompt
            and answer_format == "label"
            and phrase
            and trial.get("option_image_paths")
            and not trial.get("context_image_paths")
        ):
            # The Picture Vocabulary format the model was instruction-tuned on.
            options = " ".join(f"({label}){IMAGE_TOKEN}" for label in trial["option_labels"])
            prompt = f"Touch the image of '{phrase.group(1)}' {options}"
        return prompt, answer_format, image_paths, max_new_tokens

    def generate(
        self,
        prompt_text: str,
        image_paths: list[str] | None = None,
        max_new_tokens: int = 8,
    ) -> str:
        from llava.constants import IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token

        pil_images = load_pil_images(image_paths) or []
        text = re.sub(r"<image\d+>", IMAGE_TOKEN, prompt_text)
        if pil_images and IMAGE_TOKEN not in text:
            text = " ".join([IMAGE_TOKEN] * len(pil_images)) + "\n" + text

        conv = conv_templates[self.conv_template].copy()
        conv.append_message(conv.roles[0], text)
        conv.append_message(conv.roles[1], None)
        input_ids = (
            tokenizer_image_token(
                conv.get_prompt(), self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
            )
            .unsqueeze(0)
            .to(self.device)
        )

        images = None
        if pil_images:
            images = process_images(pil_images, self.image_processor, self.model.config)
            images = [img.to(dtype=self.dtype, device=self.device) for img in images]

        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids,
                images=images,
                image_sizes=[img.size for img in pil_images],
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
