"""Core Pydantic models for Parriot — the agentic prompt-refinement library."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel
from pydantic import Field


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
    confidence: float = Field(
        ge=0.0, le=1.0, description="How confident the analyser is in the refined prompt"
    )


class TestCase(BaseModel):
    """Test case."""

    name: str
    input: str = Field(description="Input scenario / user message to test against the prompt")
    expected_behavior: str = Field(description="What the prompt should produce or avoid")


class TestResult(BaseModel):
    """Test result."""

    test_case: TestCase
    passed: bool
    reasoning: str = Field(description="Why the prompt passed or failed this case")
    failure_detail: str | None = None


class CycleReport(BaseModel):
    """Cycle report."""

    cycle: int
    prompt_version: str
    analysis: AnalysisResult
    test_results: list[TestResult]
    all_passed: bool
    issues_fixed: int
    issues_remaining: int


class FinalReport(BaseModel):
    """Final report."""

    total_cycles: int
    original_prompt: str
    final_prompt: str
    cycle_reports: list[CycleReport]
    success: bool
    summary: str
