"""Gemini prompt templates for the research analyst agent.

Each prompt is a *system* instruction that constrains the model to return a
strict JSON object, so the analyst agent can assemble a deterministic Markdown
report from structured data.

All prompts use the standard chat-message format
(``[{"role": "system", "content": ...}, {"role": "user", "content": ...}]``).
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Shared scaffolding
# ---------------------------------------------------------------------------

# Base system persona shared by every analysis prompt.
_ANALYST_PERSONA = (
    "You are a senior research analyst. You read multiple web sources and "
    "extract precise, factual, well-supported insights. "
    "You never fabricate information. If the sources do not contain enough "
    "data for a field, return an empty list or null rather than guessing."
)

# Instruction appended to every JSON-returning prompt to enforce schema.
_JSON_RULES = (
    "Respond with a SINGLE valid JSON object only — no markdown, no code "
    "fences, no commentary. Use the exact keys specified."
)


def _build(system_body: str, schema_hint: str) -> str:
    """Assemble a full system message from persona + body + schema + rules."""
    return f"{_ANALYST_PERSONA}\n\n{system_body}\n\nSchema:\n{schema_hint}\n\n{_JSON_RULES}"


# ---------------------------------------------------------------------------
# Combined extraction prompt (single call replaces all separate ones)
# ---------------------------------------------------------------------------

#: System prompt that extracts everything in one go.
COMBINED_EXTRACTION_PROMPT = _build(
    system_body=(
        "Read the provided sources and extract all of the following in one pass:\n\n"
        "1. **Key findings** — the most important, non-trivial facts about the topic, "
        "each supported by at least one source.\n"
        "2. **Statistics** — every concrete quantitative statistic: percentages, "
        "market sizes, growth rates, counts, dates with figures, etc. Preserve "
        "original units and numbers exactly.\n"
        "3. **Trends** — the major trends relevant to the topic. A trend should "
        "reflect a directional change or emerging pattern, not a single isolated "
        "fact. Include direction label.\n"
        "4. **Challenges** — key challenges, risks, limitations, or obstacles "
        "mentioned in or implied by the sources.\n"
        "5. **Opportunities** — actionable opportunities, growth areas, or positive "
        "developments that a decision-maker could pursue.\n"
        "6. **Executive summary** — a concise 3-5 sentence summary that a busy "
        "decision-maker can read in under 30 seconds."
    ),
    schema_hint=(
        '{\n'
        '  "findings": [{"fact": "...", "sources": ["<url>"]}],\n'
        '  "statistics": [{"metric": "...", "value": "...", "year": null, "source": "<url>"}],\n'
        '  "trends": [{"trend": "...", "description": "...", "direction": "emerging|growing|declining|mature", "sources": ["<url>"]}],\n'
        '  "challenges": [{"challenge": "...", "impact": "...", "sources": ["<url>"]}],\n'
        '  "opportunities": [{"opportunity": "...", "rationale": "...", "sources": ["<url>"]}],\n'
        '  "summary": "<3-5 sentence executive summary>"\n'
        '}'
    ),
)


def sources_user_prompt(query: str, sources_text: str) -> str:
    """Build the user message that supplies the query + concatenated sources.

    Args:
        query:        The original research query / topic.
        sources_text: Pre-formatted, concatenated source content.

    Returns:
        The user-role message content.
    """
    return (
        f"Research topic:\n{query}\n\n"
        f"Sources (title / url / content):\n{sources_text}"
    )



