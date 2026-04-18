"""parriot engine — orchestrates the analyse → test → refine cycle."""

from __future__ import annotations

from typing import TYPE_CHECKING

from parriot.agents import analyse_prompt
from parriot.agents import run_all_tests
from parriot.models import CycleReport
from parriot.models import FinalReport
from parriot.models import TestCase
from parriot.models import TestResult


if TYPE_CHECKING:
    from collections.abc import Callable


class Parriot:
    """Agentic refinement loop.

    Parameters
    ----------
    original_prompt : str
        The user's initial prompt text.
    test_cases : list[TestCase]
        Scenarios the refined prompt must pass.
    max_cycles : int
        Hard cap on refinement iterations (default 5).
    on_cycle_end : callable | None
        Optional sync callback ``fn(cycle_report: CycleReport)`` called after
        each cycle.  Used by the CLI for live rendering.
    """

    def __init__(
        self,
        original_prompt: str,
        test_cases: list[TestCase],
        max_cycles: int = 5,
        on_cycle_end: Callable[[CycleReport], None] | None = None,
    ) -> None:
        """Initialize."""
        self.original_prompt = original_prompt
        self.test_cases = test_cases
        self.max_cycles = max_cycles
        self.on_cycle_end = on_cycle_end

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def run(self) -> FinalReport:
        """Run."""
        current_prompt = self.original_prompt
        cycle_reports: list[CycleReport] = []
        previous_failure_summary = ""

        for cycle_num in range(1, self.max_cycles + 1):
            # 1. Analyse current prompt
            analysis = await analyse_prompt(current_prompt, previous_failure_summary)

            # 2. Run test suite against refined prompt
            test_results: list[TestResult] = await run_all_tests(
                analysis.refined_prompt,
                self.test_cases,
            )

            all_passed = all(tr.passed for tr in test_results)
            failed = [tr for tr in test_results if not tr.passed]

            report = CycleReport(
                cycle=cycle_num,
                prompt_version=analysis.refined_prompt,
                analysis=analysis,
                test_results=test_results,
                all_passed=all_passed,
                issues_fixed=len(analysis.issues),  # issues found this cycle
                issues_remaining=len(failed),
            )
            cycle_reports.append(report)

            if self.on_cycle_end:
                self.on_cycle_end(report)

            if all_passed:
                break

            # Build failure context for the next analyser pass
            previous_failure_summary = self._build_failure_summary(failed)
            current_prompt = analysis.refined_prompt  # carry the refined prompt forward

        final_prompt = cycle_reports[-1].prompt_version
        success = cycle_reports[-1].all_passed

        return FinalReport(
            total_cycles=len(cycle_reports),
            original_prompt=self.original_prompt,
            final_prompt=final_prompt,
            cycle_reports=cycle_reports,
            success=success,
            summary=self._build_final_summary(cycle_reports, success=success),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_failure_summary(failed: list[TestResult]) -> str:
        lines = ["The following test cases FAILED and must be fixed:"]
        lines.extend(
            f"- [{tr.test_case.name}] {tr.failure_detail or tr.reasoning}" for tr in failed
        )
        return "\n".join(lines)

    @staticmethod
    def _build_final_summary(reports: list[CycleReport], *, success: bool) -> str:
        n = len(reports)
        if success:
            return (
                f"All test cases passed after {n} refinement cycle(s). "
                f"The prompt is ready for production."
            )
        total_failed = sum(1 for tr in reports[-1].test_results if not tr.passed)
        return (
            f"Stopped after {n} cycle(s) (max reached). "
            f"{total_failed} test case(s) still failing. Manual review recommended."
        )
