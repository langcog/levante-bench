"""Gemini Pro via Google Generative Language REST API."""

import base64
import mimetypes
import os
import re
import time
from pathlib import Path

import requests

from levante_bench.models.base import VLMModel
from levante_bench.models.registry import register


@register("gemini_pro")
@register("gemini15_flash")
@register("gemini20_flash")
@register("gemini25_pro")
@register("gemini3_flash")
@register("gemini35_flash_lite")
@register("gemini4_neon")
class GeminiProModel(VLMModel):
    """Gemini Pro via Google Generative Language REST API."""

    API_BASE = "https://generativelanguage.googleapis.com/v1beta"
    RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

    def __init__(
        self,
        model_name: str = "gemini-2.5-pro",
        device: str = "cpu",
        api_key_env: str = "GEMINI_API_KEY",
        timeout_s: int = 120,
        retry_attempts: int = 4,
        max_output_tokens_cap: int = 2048,
        thinking_budget: int = 128,
        thinking_level: str | None = None,
    ) -> None:
        super().__init__(model_name=model_name, device=device)
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.retry_attempts = max(1, int(retry_attempts))
        self.max_output_tokens_cap = max(1, int(max_output_tokens_cap))
        self.thinking_budget = max(0, int(thinking_budget))
        # Gemini 4 models reject thinkingBudget and take a level instead.
        self.thinking_level = thinking_level
        self.api_key: str | None = None

    def load(self) -> None:
        """Validate API key presence."""
        self.api_key = os.getenv(self.api_key_env)
        if not self.api_key:
            raise RuntimeError(
                f"{self.api_key_env} is not set. Export it before running gemini_pro."
            )

    def generate(
        self,
        prompt_text: str,
        image_paths: list[str] | None = None,
        max_new_tokens: int = 64,
    ) -> str:
        """Generate text using Gemini REST API."""
        if not self.api_key:
            raise RuntimeError("Gemini model not loaded. Call load() first.")

        parts = self._build_parts(prompt_text, image_paths)
        return self._generate_contents(
            [{"role": "user", "parts": parts}], max_new_tokens
        )

    def generate_chat(
        self,
        turns: list[dict],
        max_new_tokens: int = 64,
    ) -> str:
        """Generate the next model turn from a multi-turn chat."""
        if not self.api_key:
            raise RuntimeError("Gemini model not loaded. Call load() first.")
        contents = []
        for turn in turns:
            if turn["role"] == "user":
                contents.append({
                    "role": "user",
                    "parts": self._build_parts(turn["prompt_text"], turn.get("image_paths")),
                })
            elif turn["role"] == "assistant":
                contents.append({"role": "model", "parts": [{"text": turn["text"]}]})
            else:
                raise ValueError(f"Unsupported chat role: {turn['role']}")
        return self._generate_contents(contents, max_new_tokens)

    def _generate_contents(self, contents: list[dict], max_new_tokens: int) -> str:
        payload = {
            "contents": contents,
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": int(max_new_tokens),
                "thinkingConfig": (
                    {"thinkingLevel": self.thinking_level}
                    if self.thinking_level
                    else {"thinkingBudget": self.thinking_budget}
                ),
            },
        }

        url = f"{self.API_BASE}/models/{self.model_name}:generateContent"
        initial_budget = int(payload["generationConfig"]["maxOutputTokens"])
        retry_reasons: list[str] = []
        self.last_generation_metadata = {}
        for attempt in range(self.retry_attempts):
            try:
                response = requests.post(
                    url,
                    params={"key": self.api_key},
                    json=payload,
                    timeout=self.timeout_s,
                )
            except requests.RequestException as exc:
                if attempt < self.retry_attempts - 1:
                    retry_reasons.append("REQUEST_EXCEPTION")
                    time.sleep(min(2 ** attempt, 20))
                    continue
                raise RuntimeError(f"Gemini request error: {exc}") from exc

            if response.status_code != 200:
                if (
                    response.status_code in self.RETRYABLE_STATUS_CODES
                    and attempt < self.retry_attempts - 1
                ):
                    retry_reasons.append(f"HTTP_{response.status_code}")
                    time.sleep(min(2 ** attempt, 20))
                    continue
                raise RuntimeError(
                    f"Gemini API error {response.status_code}: {response.text[:500]}"
                )
            data = response.json()
            self.last_usage = data.get("usageMetadata") or {}
            candidates = data.get("candidates") or []
            if not candidates:
                raise RuntimeError(f"Gemini returned no candidates: {data}")

            candidate = candidates[0]
            content = candidate.get("content", {})
            out_parts = content.get("parts", []) if isinstance(content, dict) else []
            text_chunks = [p.get("text", "") for p in out_parts if isinstance(p, dict)]
            text = "\n".join([t for t in text_chunks if t]).strip()
            finish_reason = str(candidate.get("finishReason") or "").upper()
            if text:
                current_budget = int(payload["generationConfig"]["maxOutputTokens"])
                self.last_generation_metadata = {
                    "api_provider": "gemini",
                    "api_attempts": attempt + 1,
                    "api_initial_max_output_tokens": initial_budget,
                    "api_final_max_output_tokens": current_budget,
                    "api_retried_with_larger_limit": current_budget > initial_budget,
                    "api_retry_reasons": ";".join(retry_reasons),
                    "api_finish_reason": finish_reason,
                    "api_response_status": "",
                }
                return text

            # Gemini 2.5 can consume all output budget in thoughts and emit no text.
            # Retry with a larger output budget before giving up.
            current_budget = int(payload["generationConfig"]["maxOutputTokens"])
            if (
                finish_reason == "MAX_TOKENS"
                and current_budget < self.max_output_tokens_cap
                and attempt < self.retry_attempts - 1
            ):
                retry_reasons.append("MAX_TOKENS")
                payload["generationConfig"]["maxOutputTokens"] = min(
                    self.max_output_tokens_cap,
                    current_budget * 2,
                )
                continue

            self.last_generation_metadata = {
                "api_provider": "gemini",
                "api_attempts": attempt + 1,
                "api_initial_max_output_tokens": initial_budget,
                "api_final_max_output_tokens": current_budget,
                "api_retried_with_larger_limit": current_budget > initial_budget,
                "api_retry_reasons": ";".join(retry_reasons),
                "api_finish_reason": finish_reason,
                "api_response_status": "",
            }
            return ""

        return ""

    def _build_parts(self, prompt_text: str, image_paths: list[str] | None) -> list[dict]:
        """Build Gemini parts from prompt + optional image placeholders."""
        parts: list[dict] = []
        if image_paths and re.search(r"<image\d+>", prompt_text):
            chunks = re.split(r"(<image\d+>)", prompt_text)
            has_image0 = "<image0>" in prompt_text
            for chunk in chunks:
                m = re.match(r"<image(\d+)>", chunk)
                if m:
                    n = int(m.group(1))
                    idx = n if has_image0 else n - 1
                    if 0 <= idx < len(image_paths):
                        parts.append(self._image_part(image_paths[idx]))
                elif chunk.strip():
                    parts.append({"text": chunk.strip()})
            return parts

        if image_paths:
            for p in image_paths:
                parts.append(self._image_part(p))
        if prompt_text.strip():
            parts.append({"text": prompt_text.strip()})
        return parts

    def _image_part(self, image_path: str) -> dict:
        """Encode a local image path as Gemini inline_data part."""
        path = Path(image_path)
        raw = path.read_bytes()
        mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
        b64 = base64.b64encode(raw).decode("ascii")
        return {
            "inline_data": {
                "mime_type": mime_type,
                "data": b64,
            }
        }

    def parse_response(self, raw_output: str) -> str:
        return raw_output.strip()
