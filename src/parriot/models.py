"""Core Pydantic models for Parriot — the agentic prompt-refinement library."""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Any
from typing import Final
from typing import Literal

from loguru import logger
from pydantic import BaseModel
from pydantic import Field


LOGGER: Final = logger

# ---------------------------------------------------------------------------
# Structured-response schema definition
# ---------------------------------------------------------------------------


class FieldSchema(BaseModel):
    """One field in a user-defined structured output schema."""

    name: str
    type: str = Field(
        description=(
            "Python / JSON-schema type string, e.g. 'str', 'int', 'float', 'bool', "
            "'list[str]', 'Optional[str]'"
        )
    )
    description: str = ""
    required: bool = True
    default: Any | None = None


class ResponseSchema[T: BaseModel](BaseModel):
    """Describes the structured JSON output the refined prompt must produce.

    Can be supplied in three ways:
      1. Inline field definitions  (``fields`` list)
      2. A raw JSON Schema dict    (``json_schema``)
      3. A live Pydantic model     (``pydantic_model``, not serialised)
    """

    name: str = Field(default="Output", description="Logical name for this schema")
    description: str = ""
    fields: list[FieldSchema] = Field(default_factory=list)
    json_schema: dict[str, Any] | None = Field(
        default=None, description="Raw JSON Schema dict (alternative to fields)"
    )
    pydantic_model: type[T] | None = Field(default=None, exclude=True)

    model_config = {"arbitrary_types_allowed": True}

    def as_json_schema(self) -> dict[str, Any]:
        """Return a plain JSON Schema dict regardless of how the schema was supplied."""
        if self.pydantic_model is not None:
            return self.pydantic_model.model_json_schema()
        if self.json_schema:
            return self.json_schema
        properties: dict[str, Any] = {}
        required_fields: list[str] = []
        for f in self.fields:
            prop: dict[str, Any] = {}
            if f.description:
                prop["description"] = f.description
            prop["type"] = _field_type_to_jsonschema(f.type)
            if f.default is not None:
                prop["default"] = f.default
            properties[f.name] = prop
            if f.required:
                required_fields.append(f.name)
        schema: dict[str, Any] = {
            "title": self.name,
            "type": "object",
            "properties": properties,
        }
        if required_fields:
            schema["required"] = required_fields
        return schema

    def as_prompt_block(self) -> str:
        """Return a prompt-friendly description of the required output format."""
        schema = self.as_json_schema()
        lines = [
            f"## Required Output Format — {self.name}",
            "",
        ]
        if self.description:
            lines += [self.description, ""]
        lines += [
            "Your response MUST be a single valid JSON object conforming to this schema.",
            "Do not include markdown fences, preamble, or any text outside the JSON.",
            "",
            "```json",
            json.dumps(schema, indent=2),
            "```",
        ]
        return "\n".join(lines)

    def validate_json(self, raw: str) -> tuple[bool, str]:
        """Try to parse *raw* as JSON and validate it. Returns (ok, error_message)."""
        raw = raw.strip()
        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = "\n".join(raw.split("\n")[1:])
            if raw.endswith("```"):
                raw = raw[: raw.rfind("```")]
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            return False, f"Invalid JSON: {exc}"

        if self.pydantic_model is not None:
            try:
                self.pydantic_model.model_validate(data)
            except Exception as exc:
                LOGGER.exception("ResponseSchema validation failed")
                return False, str(exc)
            else:
                return True, ""

        schema = self.as_json_schema()
        missing = [k for k in schema.get("required", []) if k not in data]
        if missing:
            return False, f"Missing required field(s): {', '.join(missing)}"
        return True, ""

    @classmethod
    def from_pydantic(cls, model: type[BaseModel], description: str = "") -> ResponseSchema:
        """Convenience constructor from a live Pydantic model class."""
        return cls(
            name=model.__name__,
            description=description or (model.__doc__ or ""),
            pydantic_model=model,
        )


def _field_type_to_jsonschema(type_str: str) -> str | dict:
    """Naïve mapping of simple Python type strings to JSON Schema primitives."""
    mapping: dict[str, Any] = {
        "str": "string",
        "int": "integer",
        "float": "number",
        "bool": "boolean",
        "list": "array",
        "dict": "object",
    }
    t = type_str.strip()
    if t in mapping:
        return mapping[t]
    if t.startswith("list["):
        inner = t[5:-1]
        return {"type": "array", "items": {"type": _field_type_to_jsonschema(inner)}}
    if t.startswith("Optional["):
        inner = t[9:-1]
        return {"oneOf": [{"type": _field_type_to_jsonschema(inner)}, {"type": "null"}]}
    return "string"


# ---------------------------------------------------------------------------
# Core domain models
# ---------------------------------------------------------------------------


class Severity(StrEnum):
    """Severity."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Issue(BaseModel):
    """Issue."""

    kind: Literal["redundancy", "gap", "ambiguity", "logic_flaw"]
    severity: Severity
    location: str = Field(description="Short quote or label pinpointing where in the prompt")
    description: str
    suggestion: str


class AnalysisResult(BaseModel):
    """Analysis result."""

    summary: str = Field(description="One-paragraph executive summary of the prompt's logic")
    highlights: list[str] = Field(description="Key logical steps identified (bullet style)")
    issues: list[Issue] = Field(default_factory=list)
    refined_prompt: str = Field(description="Improved version of the prompt after fixing issues")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in the refined prompt")
    schema_coverage: str | None = Field(
        default=None,
        description="How well the refined prompt covers the required output schema fields",
    )


class TestCase(BaseModel):
    """Test case."""

    name: str
    input: str = Field(description="Input scenario / user message to test against the prompt")
    expected_behavior: str = Field(description="What the prompt should produce or avoid")
    expected_output_snapshot: dict[str, Any] | None = Field(
        default=None,
        description="Optional partial JSON snapshot; tester checks simulated output contains these \
keys/values",
    )


class TestResult(BaseModel):
    """Test result."""

    test_case: TestCase
    passed: bool
    reasoning: str = Field(description="Why the prompt passed or failed this case")
    failure_detail: str | None = None
    schema_valid: bool | None = Field(default=None)
    schema_error: str | None = Field(default=None)
    simulated_output: str | None = Field(
        default=None,
        description="JSON the tester imagines the prompt would produce (schema mode only)",
    )


class CycleReport(BaseModel):
    """Cycle report."""

    cycle: int
    prompt_version: str
    analysis: AnalysisResult
    test_results: list[TestResult]
    all_passed: bool
    issues_fixed: int
    issues_remaining: int
    schema_name: str | None = None


class FinalReport(BaseModel):
    """Final report."""

    total_cycles: int
    original_prompt: str
    final_prompt: str
    cycle_reports: list[CycleReport]
    success: bool
    summary: str
    response_schema: ResponseSchema | None = None
