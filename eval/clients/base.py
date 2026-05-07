from __future__ import annotations

from abc import ABC, abstractmethod


class ModelClient(ABC):
    @abstractmethod
    def generate(self, prompt: str, image_paths: list[str]) -> str:
        raise NotImplementedError
