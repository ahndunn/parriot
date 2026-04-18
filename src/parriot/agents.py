"""Agents for Parriot.

Two agents:
  1. AnalyserAgent  — reads a prompt, extracts logic highlights, finds
                      redundancies / gaps, returns a refined prompt.
  2. TesterAgent    — given a (refined) prompt + a test-case, decides pass/fail
                      with full chain-of-thought reasoning.
"""

from __future__ import annotations

import os
from typing import Final

from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

from parriot.models import AnalysisResult
from parriot.models import TestCase
from parriot.models import TestResult


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------


def _make_model() -> AnthropicModel:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        msg = (
            "ANTHROPIC_API_KEY is not set. "
            "Export it before running: export ANTHROPIC_API_KEY=sk-ant-..."
        )
        raise OSError(
            msg,
        )
    provider = AnthropicProvider(api_key=api_key)
    return AnthropicModel("claude-sonnet-4-20250514", provider=provider)


# ---------------------------------------------------------------------------
# Analyser Agent
# ---------------------------------------------------------------------------

_ANALYSER_SYSTEM = """\
You are an expert prompt engineer and logic analyst.

Your job is to:
1. Identify and summarise the core logical intent of the given prompt.
2. Highlight the key reasoning steps (the "happy path").
3. Surface every redundancy (repeated intent, circular logic, bloated phrasing).
4. Surface every gap (missing edge-case handling, implicit assumptions left unstated,
   under-specified behaviour).
5. Surface every ambiguity or logic flaw.
6. Produce a refined prompt that fixes all issues while preserving intent.
7. Rate your confidence in the refined prompt (0-1).

Return ONLY a valid JSON object matching the AnalysisResult schema — no markdown fences,
no preamble, no trailing text.
"""

analyser_agent: Final = Agent[None, AnalysisResult](
    model=_make_model(),
    output_type=AnalysisResult,
    system_prompt=_ANALYSER_SYSTEM,
)


# ---------------------------------------------------------------------------
# Tester Agent
# ---------------------------------------------------------------------------

_TESTER_SYSTEM = """\
You are a rigorous QA engineer specialised in evaluating AI prompts.

Given:
  • A refined prompt (the system prompt under test)
  • A test-case with an input scenario and expected behaviour

Your job is to:
1. Mentally simulate how an LLM following the refined prompt would respond to the input.
2. Decide whether that response would satisfy the expected behaviour.
3. Provide detailed chain-of-thought reasoning for your verdict.
4. If the test fails, describe precisely what is missing or wrong in the prompt.

Return ONLY a valid JSON object matching the TestResult schema (omit the test_case field,
it will be injected by the caller) — no markdown fences, no preamble.

Schema you must return:
{
  "test_case": { "name": "...", "input": "...", "expected_behavior": "..." },
  "passed": true | false,
  "reasoning": "...",
  "failure_detail": "..." | null
}
"""

tester_agent: Final = Agent[None, TestResult](
    model=_make_model(),
    output_type=TestResult,
    system_prompt=_TESTER_SYSTEM,
)


# ---------------------------------------------------------------------------
# Helper: run analysis
# ---------------------------------------------------------------------------


async def analyse_prompt(prompt: str, previous_issues: str = "") -> AnalysisResult:
    """Run the analyser agent on *prompt*."""
    user_msg = f"<prompt>\n{prompt}\n</prompt>"
    if previous_issues:
        user_msg += f"\n\n<previous_failures>\n{previous_issues}\n</previous_failures>"
        user_msg += (
            "\n\nThe prompt above already had one refinement pass. Focus especially on"
            " fixing the remaining test failures listed above."
        )
    result = await analyser_agent.run(user_msg)
    return result.output


# ---------------------------------------------------------------------------
# Helper: run a single test
# ---------------------------------------------------------------------------


async def run_test(refined_prompt: str, test_case: TestCase) -> TestResult:
    """Evaluate *test_case* against *refined_prompt*."""
    user_msg = (
        f"<refined_prompt>\n{refined_prompt}\n</refined_prompt>\n\n"
        f"<test_case>\n"
        f"  name: {test_case.name}\n"
        f"  input: {test_case.input}\n"
        f"  expected_behavior: {test_case.expected_behavior}\n"
        f"</test_case>"
    )
    result = await tester_agent.run(user_msg)
    # Inject the original test_case object so callers always have it
    out = result.output
    out.test_case = test_case
    return out


# ---------------------------------------------------------------------------
# Helper: run all tests
# ---------------------------------------------------------------------------


async def run_all_tests(refined_prompt: str, test_cases: list[TestCase]) -> list[TestResult]:
    """Run every test case, sequentially."""
    results: list[TestResult] = []
    for tc in test_cases:
        tr = await run_test(refined_prompt, tc)
        results.append(tr)
    return results
