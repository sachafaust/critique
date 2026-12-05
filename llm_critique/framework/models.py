"""Model registry: one place that lists models, their providers and their prices."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Union

import yaml
from pydantic import BaseModel, Field

DEFAULT_MODELS_FILE = Path(__file__).parent / "models.yaml"

PROVIDERS = ("anthropic", "openai", "openai_compatible", "google", "fake", "host")


class ModelSpec(BaseModel):
    """One model the framework can call."""

    alias: str
    provider: str
    api_id: str
    api_key_env: Optional[str] = None
    base_url: Optional[str] = None
    input_per_mtok: Optional[float] = None
    output_per_mtok: Optional[float] = None
    supports_temperature: bool = True
    max_output_tokens: int = 4096
    description: str = ""

    def is_available(self) -> bool:
        """True when the model can be called: fake always, others when their key is set."""
        if self.provider in ("fake", "host"):
            return True
        return bool(self.api_key_env and os.getenv(self.api_key_env))

    def cost(self, input_tokens: int, output_tokens: int) -> Optional[float]:
        """USD cost of one call, or None when a needed price is unknown."""
        if self.input_per_mtok is None or self.output_per_mtok is None:
            return None
        return (
            input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok
        ) / 1_000_000


class ModelRegistry:
    """Loads models.yaml and answers lookups by alias."""

    def __init__(self, models: List[ModelSpec]):
        self._models: Dict[str, ModelSpec] = {}
        for model in models:
            if model.provider not in PROVIDERS:
                raise ValueError(
                    f"Model '{model.alias}' has unknown provider '{model.provider}'. "
                    f"Known providers: {', '.join(PROVIDERS)}"
                )
            if model.alias in self._models:
                raise ValueError(f"Duplicate model alias '{model.alias}'")
            self._models[model.alias] = model

    @classmethod
    def load(cls, path: Optional[Union[str, Path]] = None) -> "ModelRegistry":
        file_path = Path(path) if path else DEFAULT_MODELS_FILE
        with open(file_path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return cls([ModelSpec(**entry) for entry in data.get("models", [])])

    def get(self, alias: str) -> ModelSpec:
        if alias not in self._models:
            raise KeyError(f"Unknown model '{alias}'. Known models: {', '.join(self.aliases())}")
        return self._models[alias]

    def has(self, alias: str) -> bool:
        return alias in self._models

    def aliases(self) -> List[str]:
        return list(self._models)

    def all(self) -> List[ModelSpec]:
        return list(self._models.values())
