"""Entry point for the AI Research Employee.

Uses the :class:`ManagerAgent` to orchestrate a multi-agent pipeline.

Usage:

    # Search only
    python main.py "What are the latest advances in LLM agents?"

    # Search -> Analysis -> Markdown report
    python main.py --analyze "What are the latest advances in LLM agents?"

    # Full pipeline: search -> analysis -> fact-check -> write -> review
    python main.py --full "What are the latest advances in LLM agents?"

    # Full pipeline + PDF report
    python main.py --full --pdf "What are the latest advances in LLM agents?"

    # Convert an existing Markdown file to PDF
    python main.py --md2pdf path/to/report.md
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from agents import ManagerAgent
from tools import PDFReport, sanitize_filename

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="AI Research Employee")
    parser.add_argument("query", nargs="?", help='The research query, e.g. "AI in healthcare"')
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Run analysis (search -> research -> write).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full pipeline (search -> research -> fact-check -> write -> review).",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Generate a professional PDF report.",
    )
    parser.add_argument(
        "--md2pdf",
        type=str,
        default=None,
        metavar="FILE",
        help="Convert an existing Markdown file to PDF.",
    )
    parser.add_argument("--author", type=str, default=None, help="Author name for the PDF.")
    parser.add_argument("--subtitle", type=str, default=None, help="Subtitle for the PDF.")
    parser.add_argument(
        "--async",
        action="store_true",
        dest="use_async",
        help="Use async execution where possible.",
    )
    args = parser.parse_args()

    # --- Mode: Markdown -> PDF ------------------------------------------
    if args.md2pdf:
        _run_md2pdf(Path(args.md2pdf), args.author, args.subtitle)
        return

    if not args.query:
        parser.print_help()
        raise SystemExit(1)

    # --- Determine pipeline mode ---------------------------------------
    analyze = args.analyze or args.full
    fact_check = args.full
    review = args.full

    manager = ManagerAgent()

    if args.use_async:
        state = asyncio.run(
            manager.run_async(
                args.query,
                analyze=analyze,
                fact_check=fact_check,
                review=review,
                pdf=args.pdf,
                author=args.author,
                subtitle=args.subtitle,
            )
        )
    else:
        state = manager.run(
            args.query,
            analyze=analyze,
            fact_check=fact_check,
            review=review,
            pdf=args.pdf,
            author=args.author,
            subtitle=args.subtitle,
        )

    # --- Print summary -------------------------------------------------
    print("\n" + "=" * 60)
    print(manager.summarize(state))
    print("=" * 60)

    if state.errors:
        print("\n[!] Some stages had errors:")
        for agent, err in state.errors.items():
            print(f"  - {agent}: {err}")

    if state.markdown_report and not args.pdf:
        print("\n--- Markdown Report (first 20 lines) ---")
        for line in state.markdown_report.split("\n")[:20]:
            print(line)
        if state.markdown_report.count("\n") > 20:
            print("... (truncated)")

    if state.pdf_path:
        print(f"\n[OK] PDF saved: {state.pdf_path}")


def _run_md2pdf(md_path: Path, author: str | None, subtitle: str | None) -> None:
    """Convert a Markdown file to PDF without running the pipeline."""
    if not md_path.exists():
        print(f"Error: file not found: {md_path}")
        raise SystemExit(1)

    content = md_path.read_text(encoding="utf-8")
    title = subtitle or md_path.stem.replace("_", " ").replace("-", " ").title()
    output_path = Path("output") / f"{sanitize_filename(title, max_len=80)}.pdf"

    report = PDFReport()
    report.build(
        title=title,
        content=content,
        subtitle=subtitle,
        author=author,
        output_path=output_path,
    )
    print(f"PDF saved: {output_path.resolve()}")


if __name__ == "__main__":
    main()
