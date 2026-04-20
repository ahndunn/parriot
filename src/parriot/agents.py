"""Agents for Parriot.

AnalyserAgent  — reads a prompt (+optional schema), finds issues, returns refined prompt.
TesterAgent    — given refined prompt + test-case (+optional schema), decides pass/fail.
In schema mode it also simulates the JSON output and validates it.
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING
from typing import Final

from loguru import logger
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider

from parriot.constants import Constants
from parriot.models import AnalysisResult
from parriot.models import ResponseSchema
from parriot.models import TestCase
from parriot.models import TestResult


if TYPE_CHECKING:
    from pydantic_ai.models import Model


LOGGER: Final = logger

# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------


class _ModelFactory:
    def __init__(self) -> None:
        self._model: Model | None = None

    def get_model(self) -> Model:
        if self._model is None:
            for model in (
                _get_google_model(),
                _get_open_ai_responses_model(),
                _get_open_ai_chat_model(),
                _get_anthropic_model(),
            ):
                if model is not None:
                    self._model = model
                    break
            else:
                msg = "No valid AI model configuration found. Please ensure at least one API key \
            (Google, OpenAI, or Anthropic) is set in your environment variables."
                raise OSError(msg)
        return self._model


def _get_google_model() -> GoogleModel | None:
    if (api_key := os.environ.get(Constants.ENV_KEYS.GEMINI_API_KEY)) is not None and (
        model_name := os.environ.get(Constants.ENV_KEYS.GEMINI_MODEL_NAME)
    ) is not None:
        LOGGER.info("Instantiating Google model: {}", model_name)
        provider = GoogleProvider(api_key=api_key)
        return GoogleModel(model_name, provider=provider)
    return None


def _get_open_ai_responses_model() -> OpenAIResponsesModel | None:
    if (api_key := os.environ.get(Constants.ENV_KEYS.OPENAI_RESPONSES_API_KEY)) is not None and (
        model_name := os.environ.get(Constants.ENV_KEYS.OPENAI_RESPONSES_MODEL_NAME)
    ) is not None:
        LOGGER.info("Instantiating OpenAI Responses model: {}", model_name)
        provider = OpenAIProvider(api_key=api_key)
        return OpenAIResponsesModel(model_name, provider=provider)
    return None


def _get_open_ai_chat_model() -> OpenAIChatModel | None:
    if (
        api_key := os.environ.get(Constants.ENV_KEYS.OPENAI_CHAT_COMPLETIONS_API_KEY)
    ) is not None and (
        model_name := os.environ.get(Constants.ENV_KEYS.OPENAI_CHAT_COMPLETIONS_MODEL_NAME)
    ) is not None:
        LOGGER.info("Instantiating OpenAI Chat Completions model: {}", model_name)
        provider = OpenAIProvider(api_key=api_key)
        return OpenAIChatModel(model_name, provider=provider)
    return None


def _get_anthropic_model() -> AnthropicModel | None:
    if (api_key := os.environ.get(Constants.ENV_KEYS.ANTHROPIC_API_KEY)) is not None and (
        model_name := os.environ.get(Constants.ENV_KEYS.ANTHROPIC_MODEL_NAME)
    ) is not None:
        LOGGER.info("Instantiating Anthropic model: {}", model_name)
        provider = AnthropicProvider(api_key=api_key)
        return AnthropicModel(model_name, provider=provider)
    return None


MODEL_FACTORY: Final = _ModelFactory()

# ---------------------------------------------------------------------------
# Analyser Agent
# ---------------------------------------------------------------------------

_ANALYSER_SYSTEM = """\
You are an expert prompt engineer and logic analyst.

Your job:
1. Identify and summarise the core logical intent of the given prompt.
2. Highlight the key reasoning steps (the "happy path").
3. Surface every redundancy (repeated intent, circular logic, bloated phrasing).
4. Surface every gap (missing edge-case handling, implicit assumptions, under-specified behaviour).
5. Surface every ambiguity or logic flaw.
6. When a <response_schema> block is present:
   a. Check that the prompt explicitly instructs the model to output JSON matching that schema.
   b. Check every required schema field is mentioned or implied in the prompt.
   c. Flag any schema_mismatch issues (fields never covered, conflicting instructions, etc.).
   d. Populate schema_coverage with a concise assessment.
   e. Ensure the refined prompt includes the FULL schema block verbatim so the model always
      knows the exact JSON shape expected.
7. Produce a refined prompt that fixes ALL issues while preserving intent.
8. Rate your confidence in the refined prompt (0.0–1.0).

Return ONLY a valid JSON object matching this schema — no markdown fences, no preamble:
{
  "summary": "...",
  "highlights": ["..."],
  "issues": [
    {
      "kind": "redundancy|gap|ambiguity|logic_flaw|schema_mismatch",
      "severity": "low|medium|high",
      "location": "...",
      "description": "...",
      "suggestion": "..."
    }
  ],
  "refined_prompt": "...",
  "confidence": 0.0,
  "schema_coverage": "..." or null
}
"""  # noqa: RUF001


def analyser_agent() -> Agent[None, AnalysisResult]:
    """Instantiate analyser agent."""
    return Agent[None, AnalysisResult](
        model=MODEL_FACTORY.get_model(),
        output_type=AnalysisResult,
        system_prompt=_ANALYSER_SYSTEM,
    )


# ---------------------------------------------------------------------------
# Tester Agent
# ---------------------------------------------------------------------------

_TESTER_SYSTEM = """\
You are a rigorous QA engineer specialised in evaluating AI system prompts.

Given:
  • A refined prompt (the system prompt under test)
  • A test-case with an input scenario and expected behaviour
  • Optionally: a <response_schema> block

Your job:
1. Mentally simulate how an LLM following the refined prompt would respond to the input.
2. Decide whether that response satisfies the expected behaviour.
3. When a <response_schema> is present:
   a. Simulate the exact JSON object the prompt-following LLM would return.
   b. Set schema_valid=true only if the simulated JSON strictly conforms to the schema.
   c. Set schema_error to a precise description of any schema violation.
   d. A test FAILS if schema_valid is false, even if the behavioural check passes.
4. Provide detailed chain-of-thought reasoning.
5. If the test fails, pinpoint exactly what is missing or wrong in the prompt.

Return ONLY a valid JSON object — no markdown fences, no preamble:
{
  "test_case": { "name": "...", "input": "...", "expected_behavior": "...", \
"expected_output_snapshot": null },
  "passed": true,
  "reasoning": "...",
  "failure_detail": null,
  "schema_valid": true,
  "schema_error": null,
  "simulated_output": "{ ... }" or null
}
"""


def tester_agent() -> Agent[None, TestResult]:
    """Instantiate tester agent."""
    return Agent[None, TestResult](
        model=MODEL_FACTORY.get_model(),
        output_type=TestResult,
        system_prompt=_TESTER_SYSTEM,
    )


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


async def analyse_prompt(
    prompt: str,
    previous_issues: str = "",
    response_schema: ResponseSchema | None = None,
) -> AnalysisResult:
    """Run the analyser agent on *prompt*, optionally with a schema constraint."""
    user_msg = f"<prompt>\n{prompt}\n</prompt>"

    if response_schema is not None:
        schema_json = json.dumps(response_schema.as_json_schema(), indent=2)
        user_msg += (
            f'\n\n<response_schema name="{response_schema.name}">\n'
            f"{schema_json}\n"
            f"</response_schema>"
        )
        if response_schema.description:
            user_msg += f"\n\nSchema description: {response_schema.description}"

    if previous_issues:
        user_msg += f"\n\n<previous_failures>\n{previous_issues}\n</previous_failures>"
        user_msg += (
            "\n\nThis prompt already had one refinement pass. "
            "Focus especially on fixing the remaining failures listed above."
        )

    LOGGER.debug("Analyzing:\n{}", user_msg)
    result = await analyser_agent().run(user_msg)
    LOGGER.debug("Result: {}", result)
    return result.output


async def run_test(
    refined_prompt: str,
    test_case: TestCase,
    response_schema: ResponseSchema | None = None,
) -> TestResult:
    """Evaluate *test_case* against *refined_prompt*, with optional schema validation."""
    snapshot_str = (
        json.dumps(test_case.expected_output_snapshot)
        if test_case.expected_output_snapshot
        else "null"
    )
    user_msg = (
        f"<refined_prompt>\n{refined_prompt}\n</refined_prompt>\n\n"
        f"<test_case>\n"
        f"  name: {test_case.name}\n"
        f"  input: {test_case.input}\n"
        f"  expected_behavior: {test_case.expected_behavior}\n"
        f"  expected_output_snapshot: {snapshot_str}\n"
        f"</test_case>"
    )

    if response_schema is not None:
        schema_json = json.dumps(response_schema.as_json_schema(), indent=2)
        user_msg += (
            f'\n\n<response_schema name="{response_schema.name}">\n'
            f"{schema_json}\n"
            f"</response_schema>\n\n"
            f"Simulate the JSON output the prompt would produce and validate it against the schema."
        )

    result = await tester_agent().run(user_msg)
    out = result.output
    # Always attach the original TestCase object
    out.test_case = test_case

    # Post-hoc schema validation against simulated_output (belt-and-suspenders)
    if response_schema is not None and out.simulated_output:
        ok, err = response_schema.validate_json(out.simulated_output)
        out.schema_valid = ok
        if not ok:
            out.schema_error = err
            if out.passed:
                # Downgrade to fail if JSON doesn't actually validate
                out.passed = False
                out.failure_detail = f"Schema validation failed: {err}"

    return out


async def run_all_tests(
    refined_prompt: str,
    test_cases: list[TestCase],
    response_schema: ResponseSchema | None = None,
) -> list[TestResult]:
    """Run every test case sequentially."""
    results: list[TestResult] = []
    for tc in test_cases:
        tr = await run_test(refined_prompt, tc, response_schema=response_schema)
        results.append(tr)
    return results
