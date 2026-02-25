"""Fetch daily papers from the HuggingFace API."""

import logging

import httpx

from config import HF_DAILY_PAPERS_URL, MAX_HF_PAPERS, HTTP_TIMEOUT

logger = logging.getLogger(__name__)


def fetch_daily_papers(limit: int = MAX_HF_PAPERS) -> list[dict]:
    """Fetch today's papers from HuggingFace Daily Papers API.

    Args:
        limit: Maximum number of papers to return.

    Returns:
        List of normalized paper dicts, sorted by upvotes descending.
    """
    try:
        resp = httpx.get(
            HF_DAILY_PAPERS_URL,
            params={"limit": limit},
            timeout=HTTP_TIMEOUT,
        )
        resp.raise_for_status()
        raw_papers = resp.json()
    except Exception as e:
        logger.error(f"Failed to fetch HuggingFace daily papers: {e}")
        return []

    papers = []
    for item in raw_papers:
        paper = item.get("paper", {})
        arxiv_id = paper.get("id", "")
        authors = [a.get("name", "") for a in paper.get("authors", [])]

        papers.append({
            "title": paper.get("title", "Untitled"),
            "link": f"https://huggingface.co/papers/{arxiv_id}" if arxiv_id else "",
            "summary": paper.get("summary", ""),
            "ai_summary": paper.get("ai_summary", ""),
            "ai_keywords": paper.get("ai_keywords", []),
            "authors": authors,
            "published": paper.get("publishedAt"),
            "upvotes": paper.get("upvotes", 0),
            "github_repo": paper.get("githubRepo"),
            "github_stars": paper.get("githubStars"),
            "source": "HuggingFace Daily Papers",
            "source_type": "huggingface",
            "arxiv_id": arxiv_id,
        })

    # Sort by upvotes descending
    papers.sort(key=lambda p: p.get("upvotes", 0), reverse=True)
    logger.info(f"Fetched {len(papers)} papers from HuggingFace Daily Papers")
    return papers[:limit]
