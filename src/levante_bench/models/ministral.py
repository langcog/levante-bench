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

    def _chat_messages(self, turns):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in turns:
            if turn["role"] == "user":
                images = load_pil_images(
                    turn.get("image_paths"), max_image_edge=self.max_image_edge
                )
                content = build_pil_content(turn["prompt_text"], images)
                for part in content:
                    if part["type"] == "image":
                        buffer = BytesIO()
                        part.pop("image").save(buffer, format="PNG")
                        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                        part["base64"] = f"data:image/png;base64,{encoded}"
                messages.append({"role": "user", "content": content})
            elif turn["role"] == "assistant":
                messages.append({"role": "assistant", "content": turn["text"]})
            else:
                raise ValueError(f"Unsupported chat role: {turn['role']}")
        return messages

    def _model_inputs(self, prompt_text, image_paths=None, messages=None):
        # The backend's return_tensors="pt" stacks images before padding,
        # which fails for different-sized context and option images.
        tokens = self.processor.apply_chat_template(
            messages or self._build_messages(prompt_text, image_paths), return_dict=True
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
        return inputs

    @torch.inference_mode()
    def generate(self, prompt_text, image_paths=None, max_new_tokens=1024):
        inputs = self._model_inputs(prompt_text, image_paths)
        output = self.model.generate(
            **inputs, do_sample=False, max_new_tokens=max_new_tokens
        )
        answer = output[0, inputs["input_ids"].shape[1] :]
        return self.processor.decode(answer.tolist(), skip_special_tokens=True)

    @torch.inference_mode()
    def generate_chat(self, turns, max_new_tokens=1024):
        """Generate the next assistant turn from a multi-turn chat."""
        inputs = self._model_inputs(None, messages=self._chat_messages(turns))
        output = self.model.generate(
            **inputs, do_sample=False, max_new_tokens=max_new_tokens
        )
        answer = output[0, inputs["input_ids"].shape[1] :]
        return self.processor.decode(answer.tolist(), skip_special_tokens=True)

    @torch.inference_mode()
    def score_choices(
        self,
        prompt_text: str,
        image_paths: list[str],
        choice_texts: tuple[str, str] = ("1", "2"),
    ) -> dict:
        """Return next-token logits for two one-token choices."""
        if len(choice_texts) != 2:
            raise ValueError("Ministral forced scoring expects two choices")
        choice_ids = []
        for choice in choice_texts:
            toks = self.processor.encode(choice, add_special_tokens=False)
            if len(toks) != 1:
                raise ValueError(
                    f"Choice {choice!r} must map to one token; got ids={toks}"
                )
            choice_ids.append(toks[0])
        inputs = self._model_inputs(prompt_text, image_paths)
        output = self.model(**inputs)
        selected = output.logits[0, -1, choice_ids].float()
        probs = torch.softmax(selected, dim=-1)
        return {
            "choice_texts": list(choice_texts),
            "choice_token_ids": choice_ids,
            "choice_logits": [float(selected[0].item()), float(selected[1].item())],
            "choice_probs": [float(probs[0].item()), float(probs[1].item())],
        }
