"""Extract full-text content from URLs with multi-tier fallback.

Tier 1: httpx + trafilatura (fast, works for most sites)
Tier 2: httpx + readability-lxml (fallback for sites trafilatura can't parse)
Tier 3: Claude Code CLI + Playwright MCP (for JS-heavy sites)
"""

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import httpx
import trafilatura
from readability import Document

from config import MAX_CONTENT_CHARS, HTTP_TIMEOUT, CACHE_DIR, CACHE_TTL_CONTENT

logger = logging.getLogger(__name__)

CONTENT_CACHE_DIR = CACHE_DIR / "content"


def get_content(url: str, use_cache: bool = True) -> str:
    """Get article text from a URL with caching and fallback chain.

    Returns extracted text, or empty string if all methods fail.
    """
    if not url:
        return ""

    # Check cache
    if use_cache:
        cached = _load_from_cache(url)
        if cached is not None:
            return cached

    # Tier 1: trafilatura
    content = _extract_via_trafilatura(url)

    # Tier 2: readability-lxml
    if not content:
        content = _extract_via_readability(url)

    # Tier 3: Playwright via Claude Code MCP
    if not content:
        content = _extract_via_playwright(url)

    # Truncate and cache
    if content:
        content = content[:MAX_CONTENT_CHARS]
        _save_to_cache(url, content)

    return content or ""


def _extract_via_trafilatura(url: str) -> str | None:
    """Fetch URL and extract text using trafilatura."""
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            text = trafilatura.extract(
                downloaded,
                output_format="txt",
                include_comments=False,
                include_tables=False,
            )
            if text and len(text.strip()) > 100:
                logger.debug(f"trafilatura extracted {len(text)} chars from {url}")
                return text.strip()
    except Exception as e:
        logger.debug(f"trafilatura failed for {url}: {e}")
    return None


def _extract_via_readability(url: str) -> str | None:
    """Fetch URL and extract text using readability-lxml."""
    try:
        resp = httpx.get(url, timeout=HTTP_TIMEOUT, follow_redirects=True,
                         headers={"User-Agent": "Mozilla/5.0 (compatible; AIIdeationBot/1.0)"})
        resp.raise_for_status()
        doc = Document(resp.text)
        # readability returns HTML summary; strip tags
        import re
        text = re.sub(r"<[^>]+>", " ", doc.summary())
        text = re.sub(r"\s+", " ", text).strip()
        if text and len(text) > 100:
            logger.debug(f"readability extracted {len(text)} chars from {url}")
            return text
    except Exception as e:
        logger.debug(f"readability failed for {url}: {e}")
    return None


def _extract_via_playwright(url: str) -> str | None:
    """Use Claude Code CLI with Playwright MCP to extract content from JS-heavy sites."""
    try:
        # Import here to avoid circular dependency
        from src.claude_engine import invoke_claude

        prompt = (
            f"Navigate to this URL using Playwright and extract the main article text content:\n"
            f"{url}\n\n"
            f"Return ONLY the article text, no HTML, navigation, or boilerplate."
        )
        result = invoke_claude(prompt, use_mcp=True, timeout=120)
        if result and len(result.strip()) > 100:
            logger.info(f"Playwright extracted {len(result)} chars from {url}")
            return result.strip()
    except Exception as e:
        logger.warning(f"Playwright extraction failed for {url}: {e}")
    return None


def _cache_key(url: str) -> str:
    """Generate a cache filename from a URL."""
    return hashlib.sha256(url.encode()).hexdigest()[:16]


def _load_from_cache(url: str) -> str | None:
    """Load cached content if it exists and is fresh."""
    cache_file = CONTENT_CACHE_DIR / f"{_cache_key(url)}.json"
    if not cache_file.exists():
        return None
    try:
        data = json.loads(cache_file.read_text())
        fetched_at = datetime.fromisoformat(data["fetched_at"])
        age = (datetime.now(timezone.utc) - fetched_at).total_seconds()
        if age < CACHE_TTL_CONTENT:
            return data["content"]
    except Exception:
        pass
    return None


def _save_to_cache(url: str, content: str) -> None:
    """Save content to cache."""
    CONTENT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CONTENT_CACHE_DIR / f"{_cache_key(url)}.json"
    data = {
        "url": url,
        "content": content,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
    cache_file.write_text(json.dumps(data, ensure_ascii=False))
