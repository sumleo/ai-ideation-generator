"""Configuration constants for the AI Ideation Generator."""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent
CACHE_DIR = PROJECT_ROOT / "cache"
OUTPUT_DIR = PROJECT_ROOT / "output"

# OPML source
OPML_FILE = PROJECT_ROOT / "feeds.opml"

# HuggingFace API
HF_DAILY_PAPERS_URL = "https://huggingface.co/api/daily_papers"

# ArXiv RSS feeds for AI/ML categories
ARXIV_RSS_CATEGORIES = ["cs.AI", "cs.LG", "cs.CL", "stat.ML"]
ARXIV_RSS_BASE_URL = "http://arxiv.org/rss/{category}"

# Rate limiting (seconds)
RSS_FETCH_DELAY = 1.0
ARXIV_FETCH_DELAY = 3.0
CLAUDE_CALL_DELAY = 2.0
HTTP_TIMEOUT = 15

# Content limits
MAX_CONTENT_CHARS = 8000
MAX_RSS_ENTRIES_PER_FEED = 5
MAX_HF_PAPERS = 30
MAX_PAPERS_DEFAULT = 50

# Claude CLI
CLAUDE_CMD = "claude"

# Cache TTL (seconds)
CACHE_TTL_FEEDS = 3600       # 1 hour
CACHE_TTL_CONTENT = 86400    # 24 hours
CACHE_TTL_ANALYSIS = 86400   # 24 hours

# AI/ML keywords for filtering general blog posts
AI_KEYWORDS = [
    "ai", "artificial intelligence", "machine learning", "deep learning",
    "neural network", "llm", "large language model", "transformer",
    "diffusion", "reinforcement learning", "nlp", "computer vision",
    "foundation model", "fine-tuning", "fine tuning", "rag",
    "retrieval augmented", "agent", "reasoning", "multimodal",
    "embedding", "gpt", "claude", "gemini", "llama", "mistral",
    "attention mechanism", "generative", "prompt", "benchmark",
    "tokenizer", "inference", "training", "dataset", "pretraining",
]
