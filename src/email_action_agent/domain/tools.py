"""Declarative tool registry: the single source of truth for what the agent may call."""

from dataclasses import dataclass
import math
from typing import Any, Callable, Literal, Mapping

from ..errors import PolicyError
from .models import FunctionCall


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    # JSON-schema-like property definitions: type, minimum, maximum, exclusiveMinimum.
    parameters: Mapping[str, Mapping[str, Any]]
    mutating: bool
    risk: Literal["low", "medium", "high"]
    idempotent: bool
    # (params, threshold_percent) -> True when this exact call needs human approval.
    needs_approval: Callable[[Mapping[str, Any], float], bool] | None = None

    def validate(self, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict) or set(params) != set(self.parameters):
            expected = " and ".join(sorted(self.parameters))
            raise PolicyError(f"{self.name} requires exactly {expected}")
        return {name: self._validate_value(name, params[name]) for name in self.parameters}

    def _validate_value(self, name: str, value: Any) -> int | float:
        schema = self.parameters[name]
        if isinstance(value, bool):
            raise PolicyError(f"Parameter '{name}' must not be a boolean")
        if schema["type"] == "integer":
            if not isinstance(value, int):
                raise PolicyError(f"Parameter '{name}' must be an integer")
            number: int | float = value
        else:
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise PolicyError(f"Parameter '{name}' must be a finite number")
            number = float(value)
        if "exclusiveMinimum" in schema and not number > schema["exclusiveMinimum"]:
            raise PolicyError(
                f"Parameter '{name}' must be greater than {schema['exclusiveMinimum']}"
            )
        if "minimum" in schema and not number >= schema["minimum"]:
            raise PolicyError(f"Parameter '{name}' must be at least {schema['minimum']}")
        if "maximum" in schema and not number <= schema["maximum"]:
            raise PolicyError(f"Parameter '{name}' must be at most {schema['maximum']}")
        return number

    def as_declaration(self) -> dict[str, Any]:
        """Function declaration in the shape LLM function-calling APIs expect."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {name: dict(schema) for name, schema in self.parameters.items()},
                "required": sorted(self.parameters),
                "additionalProperties": False,
            },
        }


class ToolRegistry:
    def __init__(self, specs: tuple[ToolSpec, ...]) -> None:
        self._specs = {spec.name: spec for spec in specs}

    def get(self, name: Any) -> ToolSpec:
        spec = self._specs.get(name) if isinstance(name, str) else None
        if spec is None:
            raise PolicyError(f"Function '{name}' is not allowlisted")
        return spec

    def parse_call(self, raw_call: Any) -> FunctionCall:
        if not isinstance(raw_call, dict) or set(raw_call) != {"function", "params"}:
            raise PolicyError("Each function call must contain only function and params")
        spec = self.get(raw_call["function"])
        return FunctionCall(name=spec.name, params=spec.validate(raw_call["params"]))

    def declarations(self) -> list[dict[str, Any]]:
        return [spec.as_declaration() for spec in self._specs.values()]


def _discount_exceeds(params: Mapping[str, Any], threshold_percent: float) -> bool:
    return (1.0 - params["percentage"]) * 100.0 > threshold_percent + 1e-9


CHANGE_CASE_FEES = ToolSpec(
    name="change_case_fees",
    description=(
        "Multiply a case's fees. 'percentage' is a multiplier: 0.8 applies a 20% discount "
        "and 1.25 reverses it."
    ),
    parameters={
        "id": {"type": "integer"},
        "percentage": {"type": "number", "exclusiveMinimum": 0, "maximum": 2},
    },
    mutating=True,
    risk="high",
    idempotent=False,
    needs_approval=_discount_exceeds,
)

DEFAULT_REGISTRY = ToolRegistry((CHANGE_CASE_FEES,))
