"""Parriot CLI — rich terminal interface.

Usage
-----
  python -m parriot                          # interactive wizard
  python -m parriot --file prompt.txt        # load prompt from file
  python -m parriot --schema schema.json     # load response schema
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any
from typing import Final

import click
import loguru
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress
from rich.progress import SpinnerColumn
from rich.progress import TextColumn
from rich.prompt import Confirm
from rich.prompt import Prompt
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from parriot.engine import Parriot
from parriot.models import CycleReport
from parriot.models import FieldSchema
from parriot.models import FinalReport
from parriot.models import Issue
from parriot.models import ResponseSchema
from parriot.models import Severity
from parriot.models import TestCase
from parriot.models import TestResult


LOGGER: Final = loguru.logger

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------

THEME = Theme(
    {
        "highlight": "bold cyan",
        "gap": "bold red",
        "redundancy": "bold yellow",
        "logic": "bold magenta",
        "schema_issue": "bold blue",
        "pass": "bold green",
        "fail": "bold red",
        "info": "dim white",
        "schema": "bold blue",
        "header": "bold white on blue",
    }
)

console = Console(theme=THEME)

SEVERITY_STYLE = {
    Severity.LOW: "green",
    Severity.MEDIUM: "yellow",
    Severity.HIGH: "red",
}

KIND_STYLE = {
    "redundancy": "redundancy",
    "gap": "gap",
    "ambiguity": "logic",
    "logic_flaw": "logic",
    "schema_mismatch": "schema_issue",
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
        )
    )
    console.print()


def _render_schema_summary(schema: ResponseSchema) -> None:
    """Render a compact schema overview panel."""
    js = schema.as_json_schema()
    props = js.get("properties", {})
    required = set(js.get("required", []))

    t = Table(box=box.SIMPLE_HEAD, show_header=True, header_style="bold")
    t.add_column("Field", style="schema")
    t.add_column("Type", style="dim")
    t.add_column("Required", width=10)
    t.add_column("Description")

    for field_name, field_def in props.items():
        req_mark = Text("✓", style="pass") if field_name in required else Text("–", style="dim")  # noqa: RUF001
        ftype = str(field_def.get("type", field_def.get("oneOf", "any")))
        fdesc = field_def.get("description", "")
        t.add_row(field_name, ftype, req_mark, fdesc)

    console.print(
        Panel(
            t,
            title=f"[schema]Response Schema — {schema.name}[/]",
            border_style="blue",
            padding=(0, 1),
        )
    )


def _render_issues(issues: list[Issue]) -> None:
    if not issues:
        console.print("[dim]  No issues found.[/]")
        return
    t = Table(box=box.SIMPLE_HEAD, show_header=True, header_style="bold")
    t.add_column("Kind", style="bold", width=16)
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


def _render_test_results(results: list[TestResult], *, has_schema: bool = False) -> None:
    t = Table(box=box.SIMPLE_HEAD, show_header=True, header_style="bold")
    t.add_column("Test", width=22)
    t.add_column("Result", width=8)
    if has_schema:
        t.add_column("Schema", width=8)
    t.add_column("Reasoning")

    for tr in results:
        status = Text("✓ PASS", style="pass") if tr.passed else Text("✗ FAIL", style="fail")
        detail = (
            tr.reasoning if tr.passed else f"{tr.reasoning}\n[fail]{tr.failure_detail or ''}[/]"
        )

        if has_schema:
            if tr.schema_valid is None:
                sv = Text("—", style="dim")
            elif tr.schema_valid:
                sv = Text("✓", style="pass")
            else:
                sv = Text(f"✗ {tr.schema_error or 'invalid'}", style="fail")
            t.add_row(tr.test_case.name, status, sv, detail)
        else:
            t.add_row(tr.test_case.name, status, detail)

    console.print(t)

    # Show simulated outputs in schema mode
    if has_schema:
        for tr in results:
            if tr.simulated_output:
                console.print(f"\n  [dim]Simulated output — {tr.test_case.name}:[/]")
                try:
                    pretty = json.dumps(json.loads(tr.simulated_output), indent=2)
                    console.print(Syntax(pretty, "json", theme="monokai", line_numbers=False))
                except Exception:  # noqa: BLE001
                    console.print(f"  [dim]{tr.simulated_output[:300]}[/]")


def _render_cycle(report: CycleReport) -> None:
    has_schema = report.schema_name is not None
    _rule(
        f"Cycle {report.cycle}" + (f"  ·  schema: {report.schema_name}" if has_schema else ""),
        style="cyan",
    )

    console.print(
        Panel(
            report.analysis.summary,
            title="[highlight]Logic Summary[/]",
            border_style="cyan",
            padding=(0, 1),
        )
    )

    console.print("\n[highlight]Key Logic Highlights[/]")
    for h in report.analysis.highlights:
        console.print(f"  [cyan]▸[/] {h}")

    if has_schema and report.analysis.schema_coverage:
        console.print(
            Panel(
                report.analysis.schema_coverage,
                title="[schema]Schema Coverage[/]",
                border_style="blue",
                padding=(0, 1),
            )
        )

    console.print("\n[highlight]Issues Found[/]")
    _render_issues(report.analysis.issues)

    console.print("\n[highlight]Test Results[/]")
    _render_test_results(report.test_results, has_schema=has_schema)

    conf = report.analysis.confidence
    bar_filled = int(conf * 20)
    bar = "█" * bar_filled + "░" * (20 - bar_filled)

    conf_green_thres = 0.75
    conf_yellow_thres = 0.5
    conf_style = (
        "green" if conf > conf_green_thres else ("yellow" if conf > conf_yellow_thres else "red")
    )
    console.print(f"\n  Confidence: [{conf_style}]{bar}[/] {conf:.0%}")

    verdict = (
        "[pass]All tests passed ✓[/]"
        if report.all_passed
        else f"[fail]{report.issues_remaining} test(s) still failing[/]"
    )
    console.print(f"  Verdict   : {verdict}\n")


def _render_final(report: FinalReport) -> None:
    _rule("Final Report", style="green" if report.success else "red")

    if report.success:
        console.print(
            Panel(
                f"[pass]✓ SUCCESS[/] — all tests passed in [bold]{report.total_cycles}[/] cycle(s)."
                f"\n{report.summary}",
                border_style="green",
                padding=(0, 1),
            )
        )
    else:
        console.print(
            Panel(
                f"[fail]✗ INCOMPLETE[/] — max cycles reached.\n{report.summary}",
                border_style="red",
                padding=(0, 1),
            )
        )

    if report.response_schema:
        console.print()
        _render_schema_summary(report.response_schema)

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
        "[info]Each test case has a name, an input scenario, and the expected behaviour.[/]\n"
    )
    while True:
        idx = len(cases) + 1
        name = Prompt.ask(f"  [cyan]Test {idx} name[/] (or leave blank to finish)")
        if not name.strip():
            break
        inp = Prompt.ask("  [cyan]Input / scenario[/]")
        expected = Prompt.ask("  [cyan]Expected behaviour[/]")
        # Optional snapshot
        snap_raw = Prompt.ask(
            "  [cyan]Expected output snapshot[/] (JSON, optional — press Enter to skip)",
            default="",
        )
        snapshot: dict[str, Any] | None = None
        if snap_raw.strip():
            try:
                snapshot = json.loads(snap_raw)
            except json.JSONDecodeError:
                console.print("  [fail]Invalid JSON — snapshot ignored.[/]")
        cases.append(
            TestCase(
                name=name, input=inp, expected_behavior=expected, expected_output_snapshot=snapshot
            )
        )
        console.print(f"  [pass]✓ Test case '{name}' added.[/]\n")
    return cases


def _load_test_cases_json(path: Path) -> list[TestCase]:
    data = json.loads(path.read_text())
    return [TestCase(**tc) for tc in data]


def _collect_response_schema() -> ResponseSchema | None:
    """Interactive wizard to define a structured output schema."""
    console.print("\n[schema]── Response Schema (optional) ──────────────────────────[/]")
    console.print(
        "[info]If your prompt should produce structured JSON, define the schema here.\n"
        "The analyser will check every field is covered and the tester will validate output.[/]\n"
    )
    if not Confirm.ask("  Define a structured response schema?", default=False):
        return None

    schema_name = Prompt.ask("  Schema name", default="Output")
    schema_desc = Prompt.ask("  Description (optional)", default="")

    fields: list[FieldSchema] = []
    console.print("\n  [info]Add fields (leave name blank to finish).[/]")
    while True:
        fname = Prompt.ask(f"  Field {len(fields) + 1} name (blank to finish)")
        if not fname.strip():
            break
        ftype = Prompt.ask("  Type", default="str")
        fdesc = Prompt.ask("  Description (optional)", default="")
        freq = Confirm.ask("  Required?", default=True)
        fdef_raw = Prompt.ask("  Default value (optional, JSON)", default="") if not freq else ""
        fdef: Any = None
        if fdef_raw.strip():
            try:
                fdef = json.loads(fdef_raw)
            except Exception:  # noqa: BLE001
                fdef = fdef_raw  # treat as string
        fields.append(
            FieldSchema(name=fname, type=ftype, description=fdesc, required=freq, default=fdef)
        )
        console.print(f"  [pass]✓ Field '{fname}' ({ftype}) added.[/]")

    schema = ResponseSchema(name=schema_name, description=schema_desc, fields=fields)
    console.print()
    _render_schema_summary(schema)
    return schema


def _load_schema_json(path: Path) -> ResponseSchema:
    """Load a ResponseSchema from a JSON file.

    Two supported formats:
      1. Parriot FieldSchema list:
         { "name": "MyOutput", "description": "...", "fields": [ { "name": "...", "type": "..." } \
] }
      2. Raw JSON Schema:
         { "title": "MyOutput", "type": "object", "properties": { ... } }
    """
    data = json.loads(path.read_text())

    # Format 1 — has "fields" key with our FieldSchema objects
    if "fields" in data:
        return ResponseSchema(**data)

    # Format 2 — raw JSON Schema (has "properties" or "$schema")
    name = data.get("title", path.stem)
    return ResponseSchema(name=name, json_schema=data)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


@click.command()
@click.option(
    "--file", "-f", type=click.Path(exists=True, path_type=Path), help="Load prompt from text file."
)
@click.option(
    "--tests",
    "-t",
    type=click.Path(exists=True, path_type=Path),
    help="Load test cases from JSON file.",
)
@click.option(
    "--schema",
    "-S",
    type=click.Path(exists=True, path_type=Path),
    help="Load response schema from JSON file.",
)
@click.option("--max-cycles", "-n", default=5, show_default=True, help="Maximum refinement cycles.")
@click.option(
    "--save", "-s", type=click.Path(path_type=Path), help="Save final refined prompt to file."
)
@LOGGER.catch
def main(
    file: Path | None,
    tests: Path | None,
    schema: Path | None,
    max_cycles: int,
    save: Path | None,
) -> None:
    """Parriot — agentic prompt refinement in your terminal."""
    _banner()

    prompt = _collect_prompt(file)
    if not prompt:
        console.print("[fail]No prompt provided. Exiting.[/]")
        sys.exit(1)

    console.print(
        Panel(prompt, title="[highlight]Your Prompt[/]", border_style="cyan", padding=(0, 1))
    )

    # Response schema
    response_schema: ResponseSchema | None = None
    if schema:
        response_schema = _load_schema_json(schema)
        console.print(f"\n[info]Loaded schema '[bold]{response_schema.name}[/]' from {schema}[/]")
        _render_schema_summary(response_schema)
    else:
        response_schema = _collect_response_schema()

    # Test cases
    if tests:
        test_cases = _load_test_cases_json(tests)
        console.print(f"\n[info]Loaded [bold]{len(test_cases)}[/] test case(s) from {tests}[/]")
    else:
        test_cases = _collect_test_cases()

    if not test_cases:
        console.print("[fail]No test cases provided. Exiting.[/]")
        sys.exit(1)

    mode_note = f"  ·  schema: [schema]{response_schema.name}[/]" if response_schema else ""
    console.print(
        f"\n[info]Running up to [bold]{max_cycles}[/] cycle(s) with "
        f"[bold]{len(test_cases)}[/] test case(s){mode_note}.[/]\n"
    )

    if not Confirm.ask("[highlight]Start refinement loop?[/]", default=True):
        console.print("[dim]Aborted.[/]")
        sys.exit(0)

    loop_engine = Parriot(
        original_prompt=prompt,
        test_cases=test_cases,
        max_cycles=max_cycles,
        response_schema=response_schema,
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
