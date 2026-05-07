from __future__ import annotations

from .base import ModelClient


class LocalClient(ModelClient):
    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 512) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str, image_paths: list[str]) -> str:
        raise NotImplementedError("Local multimodal client is not implemented yet")
