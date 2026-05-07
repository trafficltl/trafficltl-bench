from __future__ import annotations

import base64
import os
from pathlib import Path

from openai import OpenAI

from .base import ModelClient


def _mime_type(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    return "application/octet-stream"


def _encode_data_url(path: str) -> str:
    data = Path(path).read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:{_mime_type(path)};base64,{b64}"


class OpenAIClient(ModelClient):
    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 512) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is missing")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(api_key=api_key)

    def generate(self, prompt: str, image_paths: list[str]) -> str:
        content: list[dict] = [{"type": "input_text", "text": prompt}]
        for img_path in image_paths:
            content.append({"type": "input_image", "image_url": _encode_data_url(img_path)})
        params = {
            "model": self.model,
            "input": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "max_output_tokens": self.max_tokens,
        }
        try:
            response = self.client.responses.create(**params)
        except Exception as exc:
            msg = str(exc)
            if "Unsupported parameter: 'temperature'" not in msg:
                raise
            params.pop("temperature", None)
            response = self.client.responses.create(**params)
        text = getattr(response, "output_text", None)
        if text:
            return text.strip()
        parts = []
        for item in getattr(response, "output", []) or []:
            for c in getattr(item, "content", []) or []:
                if getattr(c, "type", "") == "output_text":
                    parts.append(getattr(c, "text", ""))
        return "\n".join(p for p in parts if p).strip()
