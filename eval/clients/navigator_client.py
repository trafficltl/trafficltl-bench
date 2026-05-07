from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from .base import ModelClient


KNOWN_MODEL_CAPABILITIES = {
    "gemma-3-27b-it": {"image_input": True},
    "mistral-small-3.1": {"image_input": True},
}


def _mime_type(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    return "application/octet-stream"


class NavigatorClient(ModelClient):
    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 512) -> None:
        api_key = os.getenv("NAVIGATOR_API_KEY")
        if not api_key:
            raise RuntimeError("NAVIGATOR_API_KEY is missing")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.base_url = os.getenv("NAVIGATOR_BASE_URL", "https://api.ai.it.ufl.edu/v1").rstrip("/")
        self.project = os.getenv("NAVIGATOR_PROJECT", "").strip() or None
        timeout_raw = (os.getenv("NAVIGATOR_TIMEOUT") or "").strip()
        self.timeout = float(timeout_raw) if timeout_raw else 60.0
        self._ensure_image_capability()

    def _request_json(self, method: str, url: str, payload: dict | None = None) -> dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url=url, method=method, data=body, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            data = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Navigator API error ({exc.code}): {data}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Navigator API connection error: {exc}") from exc

    def _ensure_image_capability(self) -> None:
        known = KNOWN_MODEL_CAPABILITIES.get(self.model)
        if known is not None:
            if not known.get("image_input", False):
                raise RuntimeError(f"Navigator model '{self.model}' does not support image input")
            return
        url = f"{self.base_url}/models/{self.model}"
        info = self._request_json("GET", url)
        supports_image = bool(
            info.get("image_input")
            or info.get("supports_images")
            or info.get("multimodal")
            or (isinstance(info.get("capabilities"), dict) and info["capabilities"].get("image_input"))
        )
        if not supports_image:
            raise RuntimeError(
                f"Navigator model '{self.model}' does not report image-input capability. "
                "Use a model with multimodal support or update the capability map."
            )

    def _build_payload(self, prompt: str, image_paths: list[str], include_temperature: bool = True) -> dict:
        content = [{"type": "text", "text": prompt}]
        for path in image_paths:
            data = Path(path).read_bytes()
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{_mime_type(path)};base64,{base64.b64encode(data).decode('utf-8')}"
                    },
                }
            )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": self.max_tokens,
        }
        if include_temperature:
            payload["temperature"] = self.temperature
        if self.project:
            payload["project"] = self.project
        return payload

    def _extract_text(self, response: dict) -> str:
        text = response.get("text") or response.get("output_text") or response.get("response")
        if isinstance(text, str):
            return text.strip()
        choices = response.get("choices") or []
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg = first.get("message") or {}
                if isinstance(msg, dict):
                    content = msg.get("content")
                    if isinstance(content, str):
                        return content.strip()
                    if isinstance(content, list):
                        parts = []
                        for item in content:
                            if isinstance(item, dict) and isinstance(item.get("text"), str):
                                parts.append(item["text"].strip())
                        if parts:
                            return "\n".join(part for part in parts if part)
                if isinstance(first.get("text"), str):
                    return first["text"].strip()
        return ""

    def generate(self, prompt: str, image_paths: list[str]) -> str:
        if not image_paths:
            raise RuntimeError("Navigator multimodal runs require image input")
        url = f"{self.base_url}/chat/completions"
        try:
            response = self._request_json("POST", url, self._build_payload(prompt, image_paths, include_temperature=True))
        except RuntimeError as exc:
            if "temperature" not in str(exc).lower():
                raise
            response = self._request_json("POST", url, self._build_payload(prompt, image_paths, include_temperature=False))
        return self._extract_text(response)
