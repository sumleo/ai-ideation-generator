"""Fetch and parse RSS/Atom feeds."""

import logging
import time
from datetime import datetime, timezone

import feedparser

from config import RSS_FETCH_DELAY, MAX_RSS_ENTRIES_PER_FEED, AI_KEYWORDS

logger = logging.getLogger(__name__)


def fetch_feed(feed_url: str, title: str = "") -> list[dict]:
    """Fetch a single RSS/Atom feed and return normalized entries.

    Returns empty list on error.
    """
    try:
        parsed = feedparser.parse(feed_url)
        if parsed.bozo and not parsed.entries:
            logger.warning(f"Failed to parse feed {title}: {parsed.bozo_exception}")
            return []

        entries = []
        for entry in parsed.entries[:MAX_RSS_ENTRIES_PER_FEED]:
            published = None
            if hasattr(entry, "published_parsed") and entry.published_parsed:
                published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc).isoformat()
            elif hasattr(entry, "updated_parsed") and entry.updated_parsed:
                published = datetime(*entry.updated_parsed[:6], tzinfo=timezone.utc).isoformat()

            entries.append({
                "title": entry.get("title", "Untitled"),
                "link": entry.get("link", ""),
                "summary": entry.get("summary", ""),
                "published": published,
                "source": title or parsed.feed.get("title", feed_url),
                "source_type": "rss",
            })
        return entries

    except Exception as e:
        logger.warning(f"Error fetching feed {title} ({feed_url}): {e}")
        return []


def fetch_all_feeds(feed_list: list[dict], delay: float = RSS_FETCH_DELAY) -> list[dict]:
    """Fetch entries from all feeds with rate limiting.

    Args:
        feed_list: List of dicts from opml_parser with keys: title, xml_url.
        delay: Seconds to wait between feed fetches.

    Returns:
        Combined list of entries sorted by date descending.
    """
    all_entries = []
    for i, feed in enumerate(feed_list):
        logger.info(f"Fetching feed {i + 1}/{len(feed_list)}: {feed['title']}")
        entries = fetch_feed(feed["xml_url"], feed["title"])
        all_entries.extend(entries)
        if i < len(feed_list) - 1:
            time.sleep(delay)

    # Sort by published date descending (entries without dates go last)
    all_entries.sort(key=lambda e: e.get("published") or "", reverse=True)
    logger.info(f"Fetched {len(all_entries)} total entries from {len(feed_list)} feeds")
    return all_entries


def filter_ai_relevant(entries: list[dict], keywords: list[str] = AI_KEYWORDS) -> list[dict]:
    """Filter entries to those likely relevant to AI/ML.

    Checks title and summary for keyword matches (case-insensitive).
    """
    keywords_lower = [k.lower() for k in keywords]
    filtered = []
    for entry in entries:
        text = f"{entry.get('title', '')} {entry.get('summary', '')}".lower()
        if any(kw in text for kw in keywords_lower):
            filtered.append(entry)

    logger.info(f"Filtered to {len(filtered)} AI-relevant entries from {len(entries)} total")
    return filtered
