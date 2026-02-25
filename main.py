#!/usr/bin/env python3
"""AI Ideation Generator — Crawl papers, analyze with Claude Code, generate research ideas.

Mimics the OpenClaw pattern: Python orchestrator handles I/O and data collection,
while Claude Code CLI serves as the autonomous reasoning engine for all analysis.
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from config import (
    CACHE_DIR, OUTPUT_DIR, OPML_FILE, PROJECT_ROOT,
    MAX_HF_PAPERS, MAX_PAPERS_DEFAULT, CLAUDE_CALL_DELAY,
)
from src.opml_parser import parse_opml
from src.rss_fetcher import fetch_all_feeds, filter_ai_relevant
from src.arxiv_fetcher import fetch_arxiv_feeds
from src.hf_papers import fetch_daily_papers
from src.content_extractor import get_content
from src.claude_engine import (
    summarize_paper, batch_analyze, generate_ideas_multiturn,
)

logger = logging.getLogger(__name__)


def main():
    args = parse_args()
    setup_logging(args.verbose)
    ensure_directories()

    logger.info("=== AI Ideation Generator ===")
    logger.info(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

    # ── Phase 1: Data Collection ──────────────────────────────────────
    all_papers = []

    if not args.skip_rss:
        logger.info("Phase 1a: Fetching RSS feeds...")
        feeds = parse_opml(OPML_FILE)
        rss_entries = fetch_all_feeds(feeds, delay=0.5)
        rss_ai = filter_ai_relevant(rss_entries)
        all_papers.extend(rss_ai)
        logger.info(f"  → {len(rss_ai)} AI-relevant posts from {len(feeds)} RSS feeds")

    if not args.skip_arxiv:
        logger.info("Phase 1b: Fetching ArXiv AI/ML feeds...")
        arxiv_papers = fetch_arxiv_feeds()
        all_papers.extend(arxiv_papers)
        logger.info(f"  → {len(arxiv_papers)} papers from ArXiv")

    if not args.skip_hf:
        logger.info("Phase 1c: Fetching HuggingFace Daily Papers...")
        hf_papers = fetch_daily_papers(limit=MAX_HF_PAPERS)
        all_papers.extend(hf_papers)
        logger.info(f"  → {len(hf_papers)} papers from HuggingFace")

    if not all_papers:
        logger.error("No papers collected from any source. Exiting.")
        sys.exit(1)

    # Deduplicate by title (case-insensitive)
    all_papers = deduplicate(all_papers)

    # Limit total papers
    max_papers = args.max_papers or MAX_PAPERS_DEFAULT
    if len(all_papers) > max_papers:
        logger.info(f"Limiting to {max_papers} papers (from {len(all_papers)})")
        all_papers = all_papers[:max_papers]

    logger.info(f"Total papers for analysis: {len(all_papers)}")

    # ── Phase 2: Content Extraction ───────────────────────────────────
    logger.info("Phase 2: Extracting content...")
    for i, paper in enumerate(all_papers):
        # HuggingFace papers already have good summaries
        if paper.get("source_type") == "huggingface":
            paper["content"] = paper.get("ai_summary") or paper.get("summary", "")
        else:
            logger.info(f"  Extracting content {i + 1}/{len(all_papers)}: {paper['title'][:60]}...")
            paper["content"] = get_content(paper.get("link", ""))

        # Fall back to RSS summary if content extraction failed
        if not paper.get("content"):
            paper["content"] = paper.get("summary", "")

    # ── Phase 3: Load Prompt Templates ────────────────────────────────
    prompts_dir = PROJECT_ROOT / "prompts"
    summarize_prompt = (prompts_dir / "summarize.txt").read_text()
    insights_prompt = (prompts_dir / "insights.txt").read_text()
    gaps_prompt = (prompts_dir / "gaps.txt").read_text()
    ideation_prompt = (prompts_dir / "ideation.txt").read_text()

    # ── Phase 4: Summarize Each Paper (Individual Claude Calls) ───────
    logger.info("Phase 3: Summarizing papers with Claude Code...")
    for i, paper in enumerate(all_papers):
        if not paper.get("content"):
            paper["claude_summary"] = f"*No content available for: {paper['title']}*"
            continue

        logger.info(f"  Summarizing {i + 1}/{len(all_papers)}: {paper['title'][:60]}...")
        paper["claude_summary"] = summarize_paper(paper, paper["content"], summarize_prompt)

        if i < len(all_papers) - 1:
            time.sleep(CLAUDE_CALL_DELAY)

    # ── Phase 5: Batch Analysis ───────────────────────────────────────
    summaries_text = format_summaries_for_analysis(all_papers)

    logger.info("Phase 4: Extracting cross-cutting insights...")
    insights = batch_analyze(summaries_text, insights_prompt)
    time.sleep(CLAUDE_CALL_DELAY)

    logger.info("Phase 5: Identifying research gaps...")
    gaps = batch_analyze(summaries_text, gaps_prompt)
    time.sleep(CLAUDE_CALL_DELAY)

    logger.info("Phase 6: Generating research ideas (multi-turn)...")
    ideas = generate_ideas_multiturn(summaries_text, insights, gaps, ideation_prompt)

    # ── Phase 6: Generate Report ──────────────────────────────────────
    logger.info("Phase 7: Generating report...")
    report = generate_report(all_papers, insights, gaps, ideas)
    output_path = save_report(report, args.output)
    logger.info(f"Report saved to: {output_path}")
    print(f"\nReport saved to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI Ideation Generator: Crawl papers, analyze with Claude, generate ideas."
    )
    parser.add_argument("--skip-rss", action="store_true",
                        help="Skip RSS feed crawling")
    parser.add_argument("--skip-hf", action="store_true",
                        help="Skip HuggingFace daily papers")
    parser.add_argument("--skip-arxiv", action="store_true",
                        help="Skip ArXiv AI/ML feeds")
    parser.add_argument("--max-papers", type=int, default=None,
                        help=f"Maximum papers to analyze (default: {MAX_PAPERS_DEFAULT})")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable verbose logging")
    parser.add_argument("--output", "-o", type=Path, default=None,
                        help="Custom output file path")
    return parser.parse_args()


def setup_logging(verbose: bool):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def ensure_directories():
    for subdir in ["feeds", "papers", "arxiv", "content", "analysis"]:
        (CACHE_DIR / subdir).mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def deduplicate(papers: list[dict]) -> list[dict]:
    """Remove duplicate papers based on title similarity."""
    seen_titles = set()
    unique = []
    for paper in papers:
        title_key = paper.get("title", "").lower().strip()
        if title_key and title_key not in seen_titles:
            seen_titles.add(title_key)
            unique.append(paper)
    logger.info(f"Deduplicated: {len(papers)} → {len(unique)} papers")
    return unique


def format_summaries_for_analysis(papers: list[dict]) -> str:
    """Format all paper summaries into text for batch analysis."""
    parts = []
    for i, paper in enumerate(papers, 1):
        summary = paper.get("claude_summary", paper.get("summary", "No summary"))
        parts.append(
            f"### Paper {i}: {paper['title']}\n"
            f"**Source**: {paper.get('source', 'Unknown')} ({paper.get('source_type', '')})\n\n"
            f"{summary}\n"
        )
    return "\n---\n\n".join(parts)


def generate_report(
    papers: list[dict],
    insights: str,
    gaps: str,
    ideas: str,
) -> str:
    """Assemble the final markdown report."""
    date_str = datetime.now().strftime("%Y-%m-%d")

    # Count sources
    source_counts = {}
    for p in papers:
        st = p.get("source_type", "unknown")
        source_counts[st] = source_counts.get(st, 0) + 1
    sources_summary = ", ".join(f"{v} from {k}" for k, v in source_counts.items())

    sections = [
        f"# AI Ideation Report — {date_str}\n",
        "## Executive Summary\n",
        f"Analyzed **{len(papers)} papers and posts** ({sources_summary}).\n",
        f"Extracted cross-cutting insights, identified research gaps, "
        f"and generated novel research ideas.\n",
        "\n---\n",
        "\n## Paper & Post Summaries\n",
    ]

    # Paper summaries
    for paper in papers:
        title = paper.get("title", "Untitled")
        source = paper.get("source", "Unknown")
        link = paper.get("link", "")
        summary = paper.get("claude_summary", paper.get("summary", "No summary available"))

        sections.append(f"### [{title}]({link})\n")
        sections.append(f"**Source**: {source}\n")
        if paper.get("authors"):
            sections.append(f"**Authors**: {', '.join(paper['authors'])}\n")
        sections.append(f"\n{summary}\n\n")

    # Analysis sections
    sections.extend([
        "\n---\n",
        "\n## Cross-Cutting Insights\n\n",
        insights or "*No insights generated.*",
        "\n\n---\n",
        "\n## Research Gaps\n\n",
        gaps or "*No gaps identified.*",
        "\n\n---\n",
        "\n## Generated Research Ideas\n\n",
        ideas or "*No ideas generated.*",
        "\n\n---\n",
        f"\n*Generated on {date_str} by AI Ideation Generator*\n",
        f"*Sources: {len(papers)} papers/posts analyzed*\n",
    ])

    return "\n".join(sections)


def save_report(report: str, custom_path: Path | None = None) -> Path:
    """Save report to output directory."""
    if custom_path:
        path = custom_path
    else:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        path = OUTPUT_DIR / f"ideation_report_{timestamp}.md"

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    return path


if __name__ == "__main__":
    main()
