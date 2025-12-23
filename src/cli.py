"""Command-line interface for the Clinical Abstraction Agent."""

import asyncio
import json
import logging
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.json import JSON
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from .agent import ClinicalAbstractionAgent
from .extraction import ClinicalExtractor
from .schemas import SchemaValidator
from .validation import ClinicalValidator, ValidationLoop

console = Console()
logger = logging.getLogger(__name__)


@click.group()
@click.option('--debug', is_flag=True, help='Enable debug logging')
def main(debug: bool):
    """Agentic Clinical Data Abstraction Agent CLI."""
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


@main.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=click.Path(), help='Output JSON file')
@click.option('--validate/--no-validate', default=True, help='Run validation')
@click.option('--pretty/--compact', default=True, help='Pretty print output')
def process(input_file: str, output: str | None, validate: bool, pretty: bool):
    """Process a clinical note and extract structured data."""
    input_path = Path(input_file)

    with console.status("[bold green]Processing clinical note..."):
        # Read input file
        clinical_note = input_path.read_text()

        # Run extraction
        extractor = ClinicalExtractor()
        result = asyncio.run(extractor.extract(clinical_note))

        # Validate if requested
        if validate:
            validator = ClinicalValidator()
            report = validator.validate(result)

            if not report.is_valid:
                console.print("[yellow]Validation issues found:[/yellow]")
                for issue in report.issues:
                    icon = "❌" if issue.issue_type == 'error' else "⚠️"
                    console.print(f"  {icon} {issue.field_path}: {issue.message}")

    # Output result
    indent = 2 if pretty else None
    json_output = json.dumps(result, indent=indent, default=str)

    if output:
        Path(output).write_text(json_output)
        console.print(f"[green]Output saved to {output}[/green]")
    else:
        console.print(Panel(JSON(json_output), title="Extracted Clinical Data"))


@main.command()
@click.argument('input_file', type=click.Path(exists=True))
def validate(input_file: str):
    """Validate a clinical data JSON file."""
    input_path = Path(input_file)

    try:
        data = json.loads(input_path.read_text())
    except json.JSONDecodeError as e:
        console.print(f"[red]Invalid JSON: {e}[/red]")
        sys.exit(1)

    validator = ClinicalValidator()
    report = validator.validate(data)

    # Display results
    if report.is_valid:
        console.print("[bold green]✓ Validation passed![/bold green]")
    else:
        console.print("[bold red]✗ Validation failed[/bold red]")

    if report.issues:
        table = Table(title="Validation Issues")
        table.add_column("Type", style="cyan")
        table.add_column("Field", style="magenta")
        table.add_column("Message")

        for issue in report.issues:
            type_style = "red" if issue.issue_type == 'error' else "yellow"
            table.add_row(
                f"[{type_style}]{issue.issue_type}[/{type_style}]",
                issue.field_path,
                issue.message
            )

        console.print(table)

    console.print(f"\n[dim]Confidence Score: {report.confidence_score:.2%}[/dim]")


@main.command()
def schema():
    """Display the clinical data JSON schema."""
    validator = SchemaValidator()
    schema_json = validator.get_schema_json()
    console.print(Panel(JSON(schema_json), title="Clinical Summary Schema"))


@main.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--max-iterations', '-m', default=3, help='Max correction iterations')
def fix(input_file: str, max_iterations: int):
    """Attempt to auto-fix validation issues in a clinical data file."""
    input_path = Path(input_file)

    try:
        data = json.loads(input_path.read_text())
    except json.JSONDecodeError as e:
        console.print(f"[red]Invalid JSON: {e}[/red]")
        sys.exit(1)

    loop = ValidationLoop(max_iterations=max_iterations)

    with console.status("[bold green]Running validation loop..."):
        corrected_data, report = loop.run(data)

    if report.auto_fixed:
        console.print("[green]Auto-fixed issues:[/green]")
        for field in report.auto_fixed:
            console.print(f"  ✓ {field}")

    if report.requires_manual_review:
        console.print("[yellow]Issues requiring manual review:[/yellow]")
        for field in report.requires_manual_review:
            console.print(f"  ! {field}")

    # Output corrected data
    output_file = input_path.with_suffix('.fixed.json')
    output_file.write_text(json.dumps(corrected_data, indent=2, default=str))
    console.print(f"\n[green]Corrected data saved to {output_file}[/green]")


@main.command()
def demo():
    """Run a demonstration with sample clinical notes."""
    sample_dir = Path(__file__).parent.parent / "data" / "sample_notes"

    if not sample_dir.exists():
        console.print("[red]Sample notes directory not found[/red]")
        sys.exit(1)

    sample_files = list(sample_dir.glob("*.txt"))

    if not sample_files:
        console.print("[red]No sample notes found[/red]")
        sys.exit(1)

    console.print("[bold]Clinical Data Abstraction Agent Demo[/bold]\n")

    for sample_file in sample_files[:2]:
        console.print(Panel(f"Processing: {sample_file.name}", style="blue"))

        # Read and display excerpt
        content = sample_file.read_text()
        excerpt = content[:500] + "..." if len(content) > 500 else content
        console.print(f"[dim]{excerpt}[/dim]\n")

        # Process
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Extracting clinical data...", total=None)

            extractor = ClinicalExtractor()
            result = asyncio.run(extractor.extract(content))

            progress.update(task, description="Validating...")

            validator = ClinicalValidator()
            report = validator.validate(result)

        # Display summary
        summary_table = Table(title="Extraction Summary")
        summary_table.add_column("Section", style="cyan")
        summary_table.add_column("Items", justify="right")

        sections = [
            ("Demographics", 1 if result.get("demographics") else 0),
            ("Diagnoses", len(result.get("diagnoses", []))),
            ("Medications", len(result.get("medications", []))),
            ("Allergies", len(result.get("allergies", []))),
            ("Lab Results", len(result.get("lab_results", []))),
            ("Vital Signs", len(result.get("vital_signs", []))),
        ]

        for section, count in sections:
            summary_table.add_row(section, str(count))

        console.print(summary_table)

        # Validation status
        if report.is_valid:
            console.print("[green]✓ Validation passed[/green]")
        else:
            console.print(f"[yellow]⚠ {len(report.issues)} validation issues[/yellow]")

        console.print(f"[dim]Confidence: {report.confidence_score:.2%}[/dim]\n")

        # Show sample JSON
        console.print(Panel(
            JSON(json.dumps(result, indent=2, default=str)[:2000] + "..."),
            title="Sample Output (truncated)"
        ))

        console.print("\n" + "=" * 60 + "\n")


@main.command()
@click.argument('directory', type=click.Path(exists=True))
@click.option('--output-dir', '-o', type=click.Path(), help='Output directory')
@click.option('--format', '-f', type=click.Choice(['json', 'jsonl']), default='json')
def batch(directory: str, output_dir: str | None, format: str):
    """Process multiple clinical notes in a directory."""
    input_dir = Path(directory)
    out_dir = Path(output_dir) if output_dir else input_dir / "output"
    out_dir.mkdir(exist_ok=True)

    files = list(input_dir.glob("*.txt"))
    console.print(f"Found {len(files)} files to process\n")

    extractor = ClinicalExtractor()
    results = []

    with Progress(console=console) as progress:
        task = progress.add_task("Processing files...", total=len(files))

        for file in files:
            content = file.read_text()
            result = asyncio.run(extractor.extract(content))
            result["source_file"] = file.name

            results.append(result)

            if format == 'json':
                output_file = out_dir / file.with_suffix('.json').name
                output_file.write_text(json.dumps(result, indent=2, default=str))

            progress.update(task, advance=1)

    if format == 'jsonl':
        output_file = out_dir / "results.jsonl"
        with output_file.open('w') as f:
            for result in results:
                f.write(json.dumps(result, default=str) + '\n')
        console.print(f"Results saved to {output_file}")
    else:
        console.print(f"Results saved to {out_dir}/")

    console.print(f"[green]Processed {len(files)} files successfully[/green]")


if __name__ == '__main__':
    main()
