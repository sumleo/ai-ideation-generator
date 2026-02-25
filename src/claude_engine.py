"""Claude Code CLI wrapper — the reasoning engine.

Mimics the OpenClaw pattern: invoke Claude Code via subprocess for all
reasoning tasks, with optional MCP tool access (Playwright) for web browsing.
"""

import json
import logging
import subprocess
import time
from pathlib import Path

from config import CLAUDE_CMD, CLAUDE_CALL_DELAY, PROJECT_ROOT

logger = logging.getLogger(__name__)

# Playwright MCP tools to auto-approve when use_mcp=True
PLAYWRIGHT_TOOLS = [
    "mcp__playwright__browser_navigate",
    "mcp__playwright__browser_snapshot",
    "mcp__playwright__browser_click",
    "mcp__playwright__browser_type",
    "mcp__playwright__browser_wait",
]


def invoke_claude(
    prompt: str,
    use_mcp: bool = False,
    system_prompt: str | None = None,
    timeout: int = 300,
    max_retries: int = 2,
) -> str:
    """Invoke Claude Code CLI and return the text result.

    Args:
        prompt: The prompt to send to Claude.
        use_mcp: If True, enable Playwright MCP tools.
        system_prompt: Optional system prompt appended via --append-system-prompt.
        timeout: Subprocess timeout in seconds.
        max_retries: Number of retries on failure.

    Returns:
        The text result from Claude's response.
    """
    cmd = [CLAUDE_CMD, "-p", "--print"]

    if use_mcp:
        cmd.extend(["--allowedTools", ",".join(PLAYWRIGHT_TOOLS)])

    if system_prompt:
        cmd.extend(["--append-system-prompt", system_prompt])

    # Prompt as positional argument
    cmd.append(prompt)

    for attempt in range(max_retries + 1):
        try:
            logger.debug(f"Claude CLI invocation (attempt {attempt + 1})")
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(PROJECT_ROOT),
            )

            if result.returncode != 0:
                logger.warning(
                    f"Claude CLI returned {result.returncode}: {result.stderr[:200]}"
                )
                if attempt < max_retries:
                    time.sleep(CLAUDE_CALL_DELAY)
                    continue
                return ""

            output = result.stdout.strip()
            if output:
                return output
            else:
                logger.warning("Claude CLI returned empty output")
                if attempt < max_retries:
                    time.sleep(CLAUDE_CALL_DELAY)
                    continue
                return ""

        except subprocess.TimeoutExpired:
            logger.warning(f"Claude CLI timed out after {timeout}s (attempt {attempt + 1})")
            if attempt < max_retries:
                time.sleep(CLAUDE_CALL_DELAY)
                continue
            return ""
        except Exception as e:
            logger.error(f"Claude CLI error: {e}")
            if attempt < max_retries:
                time.sleep(CLAUDE_CALL_DELAY)
                continue
            return ""

    return ""


def invoke_claude_with_resume(
    prompts: list[str],
    system_prompt: str | None = None,
    timeout: int = 300,
) -> list[str]:
    """Invoke Claude Code CLI with multi-turn conversation using --resume.

    Sends multiple prompts in sequence, maintaining conversation context.

    Args:
        prompts: List of prompts to send in order.
        system_prompt: Optional system prompt for the first invocation.
        timeout: Subprocess timeout per invocation.

    Returns:
        List of responses, one per prompt.
    """
    responses = []
    session_id = None

    for i, prompt in enumerate(prompts):
        cmd = [CLAUDE_CMD, "-p", "--print", "--output-format", "json"]

        if i == 0 and system_prompt:
            cmd.extend(["--append-system-prompt", system_prompt])

        if session_id:
            cmd.extend(["--resume", session_id])

        cmd.append(prompt)

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(PROJECT_ROOT),
            )

            if result.returncode != 0:
                logger.warning(f"Claude CLI multi-turn step {i + 1} failed: {result.stderr[:200]}")
                responses.append("")
                continue

            # Parse JSON to extract session_id for continuation
            try:
                data = json.loads(result.stdout)
                session_id = data.get("session_id", session_id)
                responses.append(data.get("result", result.stdout.strip()))
            except json.JSONDecodeError:
                responses.append(result.stdout.strip())

        except subprocess.TimeoutExpired:
            logger.warning(f"Claude CLI multi-turn step {i + 1} timed out")
            responses.append("")
        except Exception as e:
            logger.error(f"Claude CLI multi-turn step {i + 1} error: {e}")
            responses.append("")

        if i < len(prompts) - 1:
            time.sleep(CLAUDE_CALL_DELAY)

    return responses


def summarize_paper(paper: dict, content: str, prompt_template: str) -> str:
    """Summarize a single paper using Claude Code CLI.

    Args:
        paper: Paper metadata dict.
        content: Full text or abstract content.
        prompt_template: Prompt template with {title} and {content} placeholders.

    Returns:
        Summary text.
    """
    prompt = prompt_template.format(
        title=paper.get("title", "Untitled"),
        source=paper.get("source", "Unknown"),
        authors=", ".join(paper.get("authors", [])) if paper.get("authors") else "Unknown",
        content=content[:6000],  # Leave room for prompt overhead
    )
    return invoke_claude(prompt, timeout=120)


def batch_analyze(summaries_text: str, prompt_template: str) -> str:
    """Run a batch analysis (insights, gaps, or ideas) across all summaries.

    Args:
        summaries_text: Formatted text of all paper summaries.
        prompt_template: Prompt template with {count} and {summaries} placeholders.

    Returns:
        Analysis text.
    """
    count = summaries_text.count("###")  # rough paper count from markdown headers
    prompt = prompt_template.format(
        count=count if count > 0 else "multiple",
        summaries=summaries_text,
    )
    return invoke_claude(prompt, timeout=300)


def generate_ideas_multiturn(
    summaries_text: str,
    insights_text: str,
    gaps_text: str,
    ideation_prompt: str,
) -> str:
    """Generate research ideas using multi-turn Claude conversation.

    Step 1: Brainstorm candidate ideas.
    Step 2: Evaluate and elaborate top ideas.

    Returns:
        Formatted ideas text.
    """
    step1_prompt = ideation_prompt.format(
        summaries=summaries_text,
        insights=insights_text,
        gaps=gaps_text,
    )

    step2_prompt = (
        "Now evaluate the ideas you just generated. For each idea, score it on:\n"
        "- Novelty (1-10): How original is this compared to existing work?\n"
        "- Feasibility (1-10): Can a small team (1-3 people) execute this in 3-6 months?\n"
        "- Impact (1-10): How significant would the results be?\n\n"
        "Then select the top 5 ideas and elaborate each with:\n"
        "- A detailed technical approach (3-5 sentences)\n"
        "- Expected outcomes and deliverables\n"
        "- Key risks and mitigations\n\n"
        "Format the output as a numbered list of the top 5 ideas with full details."
    )

    responses = invoke_claude_with_resume(
        [step1_prompt, step2_prompt],
        system_prompt="You are a visionary AI researcher generating novel research ideas.",
        timeout=300,
    )

    # Return the elaborated ideas (step 2 response), or step 1 if step 2 failed
    return responses[-1] if responses[-1] else (responses[0] if responses else "")
