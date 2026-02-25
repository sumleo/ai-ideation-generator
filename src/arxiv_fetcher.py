"""Fetch recent papers from ArXiv RSS feeds for AI/ML categories."""

import logging
import re
import time

import feedparser

from config import ARXIV_RSS_CATEGORIES, ARXIV_RSS_BASE_URL, ARXIV_FETCH_DELAY

logger = logging.getLogger(__name__)


def fetch_arxiv_feeds(
    categories: list[str] = ARXIV_RSS_CATEGORIES,
    delay: float = ARXIV_FETCH_DELAY,
) -> list[dict]:
    """Fetch papers from ArXiv RSS feeds for the given categories.

    Args:
        categories: ArXiv category codes (e.g., ["cs.AI", "cs.LG"]).
        delay: Seconds between requests (ArXiv requires >= 3s).

    Returns:
        Deduplicated list of paper dicts.
    """
    seen_ids = set()
    papers = []

    for i, category in enumerate(categories):
        url = ARXIV_RSS_BASE_URL.format(category=category)
        logger.info(f"Fetching ArXiv RSS: {category}")

        try:
            parsed = feedparser.parse(url)
            for entry in parsed.entries:
                arxiv_id = _extract_arxiv_id(entry.get("link", ""))
                if not arxiv_id or arxiv_id in seen_ids:
                    continue
                seen_ids.add(arxiv_id)

                # ArXiv RSS summary often contains HTML with author list;
                # extract just the abstract text
                summary = _clean_summary(entry.get("summary", ""))

                papers.append({
                    "title": entry.get("title", "Untitled"),
                    "link": entry.get("link", ""),
                    "summary": summary,
                    "published": None,  # ArXiv RSS doesn't always include dates
                    "source": f"arxiv:{category}",
                    "source_type": "arxiv",
                    "arxiv_id": arxiv_id,
                })
        except Exception as e:
            logger.warning(f"Error fetching ArXiv RSS for {category}: {e}")

        if i < len(categories) - 1:
            time.sleep(delay)

    logger.info(f"Fetched {len(papers)} unique papers from ArXiv ({len(categories)} categories)")
    return papers


def _extract_arxiv_id(url: str) -> str | None:
    """Extract ArXiv paper ID from a URL like http://arxiv.org/abs/2602.12345."""
    match = re.search(r"(\d{4}\.\d{4,5})(v\d+)?", url)
    return match.group(1) if match else None


def _clean_summary(summary: str) -> str:
    """Clean ArXiv RSS summary HTML to plain text."""
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", summary)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text
