"""The decision profile: how the decision owner decides, told to every agent in a run.

A profile is a small YAML file with the owner's principles, risk posture, the evidence they trust,
their default horizon, how they want answers written, and what an agent may decide on its own.
Every agent gets a short version in its system prompt; the agents that write the decision (the
chair of a synthesize step, the judge of a debate) get all of it.

Where profiles are found, first match wins:
  1. `--profile PATH` (a .yaml file) or `--profile NAME` (HOME/profiles/NAME.yaml)
  2. $CRITIQUE_PROFILE, read the same way
  3. HOME/profile.yaml
`--profile none` runs without one. The record keeps the profile's name and a fingerprint of its
contents, so you can tell later which version of your profile a decision ran with.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

PROFILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
DELEGATION_LEVELS = ("decide", "propose", "escalate")


class ProfileError(ValueError):
    """The profile can't be found or doesn't match the format."""


class Risk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    posture: str = ""  # one line, in the owner's words
    one_way_doors: str = ""  # what a hard-to-reverse decision deserves
    two_way_doors: str = ""  # what an easy-to-reverse decision deserves


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trust: List[str] = Field(default_factory=list)
    discount: List[str] = Field(default_factory=list)


class Delegation(BaseModel):
    """What an agent may decide alone, what it proposes for a yes, and what it hands back."""

    model_config = ConfigDict(extra="forbid")

    decide: List[str] = Field(default_factory=list)
    propose: List[str] = Field(default_factory=list)
    escalate: List[str] = Field(default_factory=list)

    def is_set(self) -> bool:
        return bool(self.decide or self.propose or self.escalate)


class DecisionProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "profile"
    owner: str = ""  # how agents should refer to the owner, e.g. "the founder"
    principles: List[str] = Field(default_factory=list)
    risk: Risk = Field(default_factory=Risk)
    evidence: Evidence = Field(default_factory=Evidence)
    horizon: str = ""
    output: List[str] = Field(default_factory=list)
    delegation: Delegation = Field(default_factory=Delegation)
    # decision type -> style, e.g. {"hiring": "council-blind", "strategy": "frame-then-council"}
    styles: Dict[str, str] = Field(default_factory=dict)
    default_style: Optional[str] = None
    source: Optional[str] = Field(default=None, exclude=True)

    def fingerprint(self) -> str:
        """A short hash of what the agents are told, so a record names the version it ran with."""
        data = self.model_dump(exclude={"source"})
        text = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]

    def summary(self) -> Dict[str, Any]:
        return {"name": self.name, "fingerprint": self.fingerprint(),
                "delegation": self.delegation.is_set()}

    def block(self, full: bool = False) -> str:
        """The text added to an agent's system prompt.

        The short version (every agent) has the principles, risk posture and horizon. The full
        version (the agents that write the decision) adds evidence, output and delegation.
        """
        who = self.owner or "the decision owner"
        lines = [f"How {who} decides (apply this; don't repeat it back):"]

        def bullets(title: str, items: List[str]) -> None:
            if items:
                lines.append(f"{title}:")
                lines.extend(f"- {item}" for item in items)

        bullets("Principles", self.principles)
        risk = [self.risk.posture] if self.risk.posture else []
        if self.risk.one_way_doors:
            risk.append(f"Hard-to-reverse decisions: {self.risk.one_way_doors}")
        if self.risk.two_way_doors:
            risk.append(f"Easy-to-reverse decisions: {self.risk.two_way_doors}")
        bullets("Risk", risk)
        if self.horizon:
            lines.append(f"Default horizon: {self.horizon}")
        if full:
            bullets("Evidence they trust", self.evidence.trust)
            bullets("Evidence they discount", self.evidence.discount)
            bullets("How to write the answer", self.output)
            if self.delegation.is_set():
                bullets("An agent may decide alone", self.delegation.decide)
                bullets("An agent proposes for their yes", self.delegation.propose)
                bullets("An agent hands back to them", self.delegation.escalate)
        return "\n".join(lines) if len(lines) > 1 else ""

    def style_for(self, decision_type: Optional[str]) -> Optional[str]:
        if decision_type and decision_type in self.styles:
            return self.styles[decision_type]
        return self.default_style


DELEGATION_CONTRACT = (
    "DELEGATION: <decide, propose or escalate>: <which of the owner's delegation rules applies, "
    "in one line>   (decide: an agent may act on this alone; propose: it needs the owner's yes; "
    "escalate: the owner should make this call)"
)


def critique_home_dir(home: Optional[Union[str, Path]] = None) -> Path:
    from .runstore import critique_home

    return critique_home(home)


def _read(path: Path) -> DecisionProfile:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ProfileError(f"can't read the profile {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ProfileError(f"{path}: a profile is a YAML mapping")
    data.setdefault("name", path.stem if path.stem != "profile" else "profile")
    try:
        profile = DecisionProfile.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        raise ProfileError(f"{path}: {problems}") from exc
    for kind, style in profile.styles.items():
        if not isinstance(style, str) or not style:
            raise ProfileError(f"{path}: styles.{kind} must name a style")
    profile.source = str(path)
    return profile


def resolve_path(ref: Optional[str], home: Optional[Union[str, Path]] = None,
                 env: Optional[Dict[str, str]] = None) -> Optional[Path]:
    """The file a profile reference points to, or None for no profile."""
    env = os.environ if env is None else env
    home_dir = critique_home_dir(home)
    ref = ref if ref is not None else env.get("CRITIQUE_PROFILE")
    if ref is None or ref == "":
        default = home_dir / "profile.yaml"
        return default if default.exists() else None
    if ref.lower() in ("none", "off"):
        return None
    candidate = Path(ref).expanduser()
    if candidate.suffix.lower() in (".yaml", ".yml"):
        if not candidate.exists():
            raise ProfileError(f"no profile file at {candidate}")
        return candidate
    if not PROFILE_NAME.match(ref):
        raise ProfileError(f"'{ref}' is not a profile name or a .yaml file")
    named = home_dir / "profiles" / f"{ref}.yaml"
    if named.exists():
        return named
    if ref == "profile" and (home_dir / "profile.yaml").exists():
        return home_dir / "profile.yaml"
    raise ProfileError(f"no profile called '{ref}' (looked for {named})")


def load_profile(ref: Optional[str] = None, home: Optional[Union[str, Path]] = None,
                 env: Optional[Dict[str, str]] = None) -> Optional[DecisionProfile]:
    path = resolve_path(ref, home, env)
    return _read(path) if path else None


def parse_profile(data: Dict[str, Any]) -> DecisionProfile:
    """A profile from a mapping (the app sends one as JSON)."""
    try:
        return DecisionProfile.model_validate(data)
    except ValidationError as exc:
        raise ProfileError("; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        )) from exc


STARTER = """\
# Your decision profile. Every agent in a run reads a short version of it, and the agent that
# writes the decision reads all of it. Keep it to what you actually apply; delete what you don't.
# The record of each run keeps this file's name and a fingerprint of its contents.
name: {name}
owner: the decision owner          # how agents refer to you, e.g. "the CTO" or "Sam"

principles:
  - Prefer moves that are easy to reverse, and move fast on those.
  - When data exists, it beats opinion; say which data would settle the question.
  - Name the tradeoff out loud; don't pretend a choice has no cost.

risk:
  posture: Moderate. Accept downside that is survivable and visible early.
  one_way_doors: Slow down, get a second view, write down what would make us stop.
  two_way_doors: Decide quickly with the best available information and set a review date.

evidence:
  trust: [measured results from our own users, small experiments, people who have done it before]
  discount: [vendor claims, single anecdotes, benchmarks that don't match our workload]

horizon: 12 months, unless the question says otherwise

output:
  - Lead with the call and a confidence.
  - Say what would change the call.
  - Keep dissent visible; don't average it away.

# What an agent may do with a decision on its own. The chair labels each decision
# decide, propose or escalate against these rules.
delegation:
  decide: [reversible choices inside these principles that cost under $500]
  propose: [anything that touches customers, money over $500, or another team's work]
  escalate: [hiring, firing, legal, security incidents, anything hard to reverse]

# Styles to use by default, by kind of decision (see `critique-flow styles`).
styles:
  strategy: frame-then-council
  architecture: council-blind
  hiring: council
default_style: council
"""


def write_starter(home: Optional[Union[str, Path]] = None, name: str = "profile",
                  force: bool = False) -> Path:
    """Write a starter profile to HOME/profile.yaml (or HOME/profiles/NAME.yaml)."""
    if not PROFILE_NAME.match(name):
        raise ProfileError(f"'{name}' is not a valid profile name")
    home_dir = critique_home_dir(home)
    if name == "profile":
        path = home_dir / "profile.yaml"
    else:
        path = home_dir / "profiles" / f"{name}.yaml"
    if path.exists() and not force:
        raise ProfileError(f"{path} already exists; edit it, or pass --force to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(STARTER.format(name=name), encoding="utf-8")
    return path


def parse_delegation(text: str) -> Optional[Dict[str, str]]:
    """Read a DELEGATION line: {"level": decide|propose|escalate, "reason": ...}."""
    matches = re.findall(r"^[\s>*_#-]*DELEGATION[\s*_]*:[\s*_]*(.+?)[\s*_]*$", text,
                         re.IGNORECASE | re.MULTILINE)
    if not matches:
        return None
    value = matches[-1].strip()
    level_match = re.match(r"^[<\[(]?\s*(decide|propose|escalate)\b[>\])]?\s*[:\-–,]?\s*(.*)$",
                           value, re.IGNORECASE)
    if not level_match:
        return None
    return {"level": level_match.group(1).lower(), "reason": level_match.group(2).strip()}
