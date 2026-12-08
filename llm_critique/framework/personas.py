"""Persona library: reads the existing persona YAML files without the legacy LangChain stack."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_PERSONAS_DIR = Path(__file__).resolve().parent.parent / "personas"
_SKIP_FILES = {"persona_template"}


class Persona(BaseModel):
    """An expert persona as defined in llm_critique/personas/*.yaml."""

    model_config = ConfigDict(extra="allow")

    key: str
    name: str
    description: str = ""
    core_principles: List[str] = Field(default_factory=list)
    critique_style: Dict[str, str] = Field(default_factory=dict)
    key_questions: List[str] = Field(default_factory=list)
    decision_frameworks: List[str] = Field(default_factory=list)
    red_flags: List[str] = Field(default_factory=list)
    success_indicators: List[str] = Field(default_factory=list)
    expertise_domains: List[str] = Field(default_factory=list)

    def system_prompt(self) -> str:
        def bullets(items: List[str], limit: int) -> str:
            return "\n".join(f"- {item}" for item in items[:limit])

        parts = [f"You are {self.name}. {self.description}".strip()]
        if self.core_principles:
            parts.append("Principles you apply:\n" + bullets(self.core_principles, 6))
        if self.key_questions:
            parts.append("Questions you always ask:\n" + bullets(self.key_questions, 5))
        if self.decision_frameworks:
            parts.append("Decision frameworks you use:\n" + bullets(self.decision_frameworks, 4))
        if self.red_flags:
            parts.append("Red flags you watch for:\n" + bullets(self.red_flags, 5))
        style = self.critique_style
        if style:
            parts.append(
                "Your style: "
                + "; ".join(f"{key.replace('_', ' ')}: {value}" for key, value in style.items())
            )
        parts.append(f"Reason and respond as {self.name} would.")
        return "\n\n".join(parts)


class PersonaLibrary:
    def __init__(self, directories: Optional[List[Union[str, Path]]] = None):
        self.directories = [Path(d) for d in (directories or [DEFAULT_PERSONAS_DIR])]
        self._cache: Dict[str, Persona] = {}

    def keys(self) -> List[str]:
        found = set()
        for directory in self.directories:
            if directory.exists():
                found.update(
                    path.stem for path in directory.glob("*.yaml") if path.stem not in _SKIP_FILES
                )
        return sorted(found)

    def has(self, key: str) -> bool:
        return key in self.keys()

    def get(self, key: str) -> Persona:
        if key in self._cache:
            return self._cache[key]
        for directory in reversed(self.directories):
            path = directory / f"{key}.yaml"
            if path.exists():
                with open(path, "r", encoding="utf-8") as handle:
                    data = yaml.safe_load(handle) or {}
                data.setdefault("name", key)
                persona = Persona(key=key, **data)
                self._cache[key] = persona
                return persona
        raise KeyError(f"Unknown persona '{key}'. Known personas: {', '.join(self.keys())}")
