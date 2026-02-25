"""Parse OPML files to extract RSS feed URLs."""

import logging
import xml.etree.ElementTree as ET
from pathlib import Path

logger = logging.getLogger(__name__)


def parse_opml(opml_path: Path) -> list[dict]:
    """Parse an OPML file and extract RSS feed information.

    Args:
        opml_path: Path to the OPML file.

    Returns:
        List of dicts with keys: title, xml_url, html_url.
    """
    tree = ET.parse(opml_path)
    root = tree.getroot()
    feeds = []

    for outline in root.iter("outline"):
        xml_url = outline.get("xmlUrl")
        if xml_url:
            feeds.append({
                "title": outline.get("title", outline.get("text", "")),
                "xml_url": xml_url,
                "html_url": outline.get("htmlUrl", ""),
            })

    logger.info(f"Parsed {len(feeds)} feeds from {opml_path.name}")
    return feeds
