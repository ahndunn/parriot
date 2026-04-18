"""Parriot CLI — rich terminal interface.

Usage
-----
  python -m parriot.cli                      # interactive wizard
  python -m parriot.cli --file prompt.txt    # load prompt from file
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Final

import click
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress
from rich.progress import SpinnerColumn
from rich.progress import TextColumn
from rich.prompt import Confirm
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from parriot.engine import Parriot
from parriot.models import CycleReport
from parriot.models import FinalReport
from parriot.models import Issue
from parriot.models import Severity
from parriot.models import TestCase


if TYPE_CHECKING:
    from parriot import TestResult


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------

THEME: Final = Theme(
    {
        "highlight": "bold cyan",
        "gap": "bold red",
        "redundancy": "bold yellow",
        "logic": "bold magenta",
        "pass": "bold green",
        "fail": "bold red",
        "info": "dim white",
        "header": "bold white on blue",
    },
)

console: Final = Console(theme=THEME)

SEVERITY_STYLE: Final = {
    Severity.LOW: "green",
    Severity.MEDIUM: "yellow",
    Severity.HIGH: "red",
}

KIND_STYLE: Final = {
    "redundancy": "redundancy",
    "gap": "gap",
    "ambiguity": "logic",
    "logic_flaw": "logic",
}


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def _rule(title: str, style: str = "blue") -> None:
    console.print(Rule(f"[bold {style}]{title}[/]", style=style))


def _banner() -> None:
    console.print()
    console.print(
        Panel(
            Text.assemble(
                ("  Parriot", "bold cyan"),
                ("  ·  ", "dim"),
                ("Agentic Prompt Refinement", "bold white"),
                ("  ·  ", "dim"),
                ("powered by pydantic-ai", "dim cyan"),
            ),
            box=box.DOUBLE_EDGE,
            border_style="cyan",
            padding=(0, 2),
        ),
    )
    console.print()


def _render_issues(issues: list[Issue]) -> None:
    if not issues:
        console.print("[dim]  No issues found.[/]")
        return
    t = Table(box=box.SIMPLE_HEAD, show_header=True, header_style="bold")
    t.add_column("Kind", style="bold", width=14)
    t.add_column("Severity", width=8)
    t.add_column("Location", width=20)
    t.add_column("Description")
    t.add_column("Suggestion", style="dim")
    for issue in issues:
        t.add_row(
            Text(issue.kind, style=KIND_STYLE.get(issue.kind, "white")),
            Text(issue.severity.value, style=SEVERITY_STYLE[issue.severity]),
            f"[italic]{issue.location[:40]}[/]",
            issue.description,
            issue.suggestion,
        )
    console.print(t)


def _render_test_results(results: list[TestResult]) -> None:
    t = Table(box=box.SIMPLE_HEAD, show_header=True, header_style="bold")
    t.add_column("Test", width=24)
    t.add_column("Result", width=8)
    t.add_column("Reasoning")
    for tr in results:
        status = Text("✓ PASS", style="pass") if tr.passed else Text("✗ FAIL", style="fail")
        detail = (
            tr.reasoning if tr.passed else f"{tr.reasoning}\n[fail]{tr.failure_detail or ''}[/]"
        )
        t.add_row(tr.test_case.name, status, detail)
    console.print(t)


def _render_cycle(report: CycleReport) -> None:
    _rule(f"Cycle {report.cycle}", style="cyan")

    # Summary
    console.print(
        Panel(
            report.analysis.summary,
            title="[highlight]Logic Summary[/]",
            border_style="cyan",
            padding=(0, 1),
        ),
    )

    # Highlights
    console.print("\n[highlight]Key Logic Highlights[/]")
    for h in report.analysis.highlights:
        console.print(f"  [cyan]▸[/] {h}")

    # Issues
    console.print("\n[highlight]Issues Found[/]")
    _render_issues(report.analysis.issues)

    # Test results
    console.print("\n[highlight]Test Results[/]")
    _render_test_results(report.test_results)

    # Confidence meter
    conf = report.analysis.confidence
    bar_filled = int(conf * 20)
    bar = "█" * bar_filled + "░" * (20 - bar_filled)
    conf_style = "green" if conf > 0.75 else ("yellow" if conf > 0.5 else "red")  # noqa: PLR2004
    console.print(f"\n  Confidence: [{conf_style}]{bar}[/] {conf:.0%}")

    verdict = (
        "[pass]All tests passed ✓[/]"
        if report.all_passed
        else f"[fail]{report.issues_remaining} test(s) still failing[/]"
    )
    console.print(f"  Verdict   : {verdict}\n")


def _render_final(report: FinalReport) -> None:
    _rule("Final Report", style="green" if report.success else "red")

    # Status badge
    if report.success:
        console.print(
            Panel(
                f"[pass]✓ SUCCESS[/] — all tests passed in [bold]{report.total_cycles}[/] cycle(s)."
                "\n{report.summary}",
                border_style="green",
                padding=(0, 1),
            ),
        )
    else:
        console.print(
            Panel(
                f"[fail]✗ INCOMPLETE[/] — max cycles reached.\n{report.summary}",
                border_style="red",
                padding=(0, 1),
            ),
        )

    # Side-by-side diff
    console.print("\n[highlight]Original Prompt[/]")
    console.print(Panel(report.original_prompt, border_style="dim", padding=(0, 1)))
    console.print("\n[highlight]Final Refined Prompt[/]")
    console.print(Panel(report.final_prompt, border_style="green", padding=(0, 1)))
    console.print()


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------


def _collect_prompt(file: Path | None) -> str:
    if file:
        console.print(f"[info]Loading prompt from [bold]{file}[/]...[/]")
        return file.read_text().strip()

    console.print("[highlight]Enter your prompt.[/] Type [bold]END[/] on a blank line when done.\n")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip().upper() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _collect_test_cases() -> list[TestCase]:
    cases: list[TestCase] = []
    console.print("\n[highlight]Define test cases.[/]")
    console.print(
        "[info]Each test case has a name, an input scenario, and the expected behaviour.[/]\n",
    )

    while True:
        idx = len(cases) + 1
        name = Prompt.ask(f"  [cyan]Test {idx} name[/] (or leave blank to finish)")
        if not name.strip():
            break
        inp = Prompt.ask("  [cyan]Input / scenario[/]")
        expected = Prompt.ask("  [cyan]Expected behaviour[/]")
        cases.append(TestCase(name=name, input=inp, expected_behavior=expected))
        console.print(f"  [pass]✓ Test case '{name}' added.[/]\n")

    return cases


def _load_test_cases_json(path: Path) -> list[TestCase]:
    data = json.loads(path.read_text())
    return [TestCase(**tc) for tc in data]


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


@click.command()
@click.option(
    "--file",
    "-f",
    type=click.Path(exists=True, path_type=Path),
    help="Load prompt from text file.",
)
@click.option(
    "--tests",
    "-t",
    type=click.Path(exists=True, path_type=Path),
    help="Load test cases from JSON file.",
)
@click.option("--max-cycles", "-n", default=5, show_default=True, help="Maximum refinement cycles.")
@click.option(
    "--save",
    "-s",
    type=click.Path(path_type=Path),
    help="Save final refined prompt to file.",
)
def main(
    file: Path | None,
    tests: Path | None,
    max_cycles: int,
    save: Path | None,
) -> None:
    """Parriot — agentic prompt refinement in your terminal."""
    _banner()

    # Collect prompt
    prompt = _collect_prompt(file)
    if not prompt:
        console.print("[fail]No prompt provided. Exiting.[/]")
        sys.exit(1)

    console.print(
        Panel(prompt, title="[highlight]Your Prompt[/]", border_style="cyan", padding=(0, 1)),
    )

    # Collect test cases
    if tests:
        test_cases = _load_test_cases_json(tests)
        console.print(f"\n[info]Loaded [bold]{len(test_cases)}[/] test case(s) from {tests}[/]")
    else:
        test_cases = _collect_test_cases()

    if not test_cases:
        console.print("[fail]No test cases provided. Exiting.[/]")
        sys.exit(1)

    console.print(
        f"\n[info]Running up to [bold]{max_cycles}[/] refinement cycle(s) with [bold]"
        f"{len(test_cases)}[/] test case(s).[/]\n",
    )

    if not Confirm.ask("[highlight]Start refinement loop?[/]", default=True):
        console.print("[dim]Aborted.[/]")
        sys.exit(0)

    # Run the loop
    loop_engine = Parriot(
        original_prompt=prompt,
        test_cases=test_cases,
        max_cycles=max_cycles,
        on_cycle_end=_render_cycle,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task("Running refinement loop …", total=None)

        final: FinalReport = asyncio.run(loop_engine.run())
        progress.stop()

    _render_final(final)

    # Optionally save
    if save:
        save.write_text(final.final_prompt)
        console.print(f"[pass]Refined prompt saved to [bold]{save}[/][/]")
    elif Confirm.ask("Save refined prompt to file?", default=False):
        out_path = Path(Prompt.ask("Output path", default="refined_prompt.txt"))
        out_path.write_text(final.final_prompt)
        console.print(f"[pass]Saved to [bold]{out_path}[/][/]")

    sys.exit(0 if final.success else 1)


if __name__ == "__main__":
    main()
