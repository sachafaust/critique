"""Decision flow framework.

Configure persona, model and flow independently:

- personas: llm_critique/personas/*.yaml (who is reasoning)
- models:   llm_critique/framework/models.yaml (which model, provider and price)
- flows:    YAML specs composed from registered primitives (how agents work together)

Every flow returns a DecisionRecord, so different flows can be compared on the same question.
"""

from .engine import run_flow, run_flow_sync
from .models import ModelRegistry, ModelSpec
from .personas import Persona, PersonaLibrary
from .primitives import REGISTRY as PRIMITIVES
from .record import Contribution, DecisionRecord, Event, RunResult
from .spec import FlowSpec, FlowStore, LoadedFlow, estimate, validate_flow

__all__ = [
    "Contribution",
    "DecisionRecord",
    "Event",
    "FlowSpec",
    "FlowStore",
    "LoadedFlow",
    "ModelRegistry",
    "ModelSpec",
    "PRIMITIVES",
    "Persona",
    "PersonaLibrary",
    "RunResult",
    "estimate",
    "run_flow",
    "run_flow_sync",
    "validate_flow",
]
