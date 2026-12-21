"""Ministral 3 Instruct via Transformers and mistral-common."""

import base64
from io import BytesIO

import torch

from levante_bench.models._common import DTYPE_MAP, build_pil_content, load_pil_images
from levante_bench.models.base import SYSTEM_PROMPT, VLMModel
from levante_bench.models.registry import register


@register("ministral")
class MinistralModel(VLMModel):
    def __init__(
        self,
        model_name: str,
        device: str = "cpu",
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        max_image_edge: int = 512,
    ):
        super().__init__(model_name, device)
        self.dtype = DTYPE_MAP[dtype]
        self.attn_implementation = attn_implementation
        self.max_image_edge = max_image_edge

    def load(self) -> None:
        from transformers import Mistral3ForConditionalGeneration, MistralCommonBackend

        self.processor = MistralCommonBackend.from_pretrained(self.model_name)
        self.model = Mistral3ForConditionalGeneration.from_pretrained(
            self.model_name,
            dtype=self.dtype,
            attn_implementation=self.attn_implementation,
            device_map=self.device,
        ).eval()

    def _build_messages(self, prompt_text, image_paths=None):
        images = load_pil_images(image_paths, max_image_edge=self.max_image_edge)
        content = build_pil_content(prompt_text, images)
        for part in content:
            if part["type"] == "image":
                buffer = BytesIO()
                part.pop("image").save(buffer, format="PNG")
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                part["base64"] = f"data:image/png;base64,{encoded}"
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]

    @torch.inference_mode()
    def generate(self, prompt_text, image_paths=None, max_new_tokens=1024):
        # The backend's return_tensors="pt" stacks images before padding,
        # which fails for different-sized context and option images.
        tokens = self.processor.apply_chat_template(
            self._build_messages(prompt_text, image_paths), return_dict=True
        )
        inputs = {
            key: torch.tensor(tokens[key], device=self.device).unsqueeze(0)
            for key in ("input_ids", "attention_mask")
        }
        if "pixel_values" in tokens:
            images = [torch.as_tensor(image) for image in tokens["pixel_values"]]
            sizes = [image.shape[-2:] for image in images]
            height, width = map(max, zip(*sizes))
            padded = [
                torch.nn.functional.pad(image, (0, width - w, 0, height - h))
                for image, (h, w) in zip(images, sizes)
            ]
            inputs["pixel_values"] = torch.stack(padded).to(self.device, self.dtype)
            inputs["image_sizes"] = torch.tensor(sizes, device=self.device)

        output = self.model.generate(
            **inputs, do_sample=False, max_new_tokens=max_new_tokens
        )
        answer = output[0, inputs["input_ids"].shape[1] :]
        return self.processor.decode(answer.tolist(), skip_special_tokens=True)
