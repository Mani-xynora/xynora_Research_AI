from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Protocol

logger = logging.getLogger(__name__)


# ── Pluggable LLM interface ──────────────────────────────────────────


class LLMCaller(Protocol):
    async def __call__(self, prompt: str) -> str: ...


async def _stub_llm(prompt: str) -> str:
    logger.info("LLM stub called — replace with a real LLMCaller")
    return f"I am a stub response for: {prompt[:80]}..."


# ── Data types ────────────────────────────────────────────────────────


@dataclass
class Source:
    index: int
    url: str
    title: str
    raw_content: str


@dataclass
class DeepSearchResult:
    answer: str
    sources: list[dict]  # [{"index": int, "url": str, "title": str}]


# ── Step 1: Decompose query ──────────────────────────────────────────


DECOMPOSE_PROMPT = """\
You are a research query decomposer. Break the following question into \
2–5 focused sub-queries that together cover the topic.

Return ONLY a JSON array of strings, no other text.

Question: {query}
"""


async def decompose_query(query: str, llm: LLMCaller) -> list[str]:
    prompt = DECOMPOSE_PROMPT.replace("{query}", query)
    raw = await llm(prompt)
    parsed = _try_parse_json_array(raw)
    if parsed:
        return parsed[:5]
    logger.warning("LLM decompose returned unparseable output, using query as-is")
    return [query]


def _try_parse_json_array(text: str) -> list[str] | None:
    import re

    m = re.search(r"\[[\s\S]*?\]", text)
    if not m:
        return None
    import json

    try:
        parsed = json.loads(m[0])
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, list) and all(isinstance(s, str) for s in parsed):
        return parsed
    return None


# ── Step 2: Tavily search ────────────────────────────────────────────


async def run_tavily_search(sub_queries: list[str]) -> dict[str, list[dict]]:
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

    async def _search_one(q: str) -> tuple[str, list[dict]]:
        try:
            resp = await asyncio.to_thread(
                client.search,
                query=q,
                search_depth="advanced",
                max_results=5,
                include_raw_content=True,
            )
            raw_results = resp.get("results", [])
        except Exception as exc:
            logger.warning("Tavily search failed for %r: %s", q, exc)
            return q, []

        normalized: list[dict] = []
        for r in raw_results:
            normalized.append(
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "snippet": r.get("content", ""),
                    "raw_content": r.get("raw_content", ""),
                }
            )
        return q, normalized

    results = await asyncio.gather(*[_search_one(q) for q in sub_queries])
    return dict(results)


# ── Step 3: Extract content ──────────────────────────────────────────


def _prefer_raw_content(item: dict) -> str:
    raw = (item.get("raw_content") or "").strip()
    if len(raw) > 200:
        return raw
    snippet = (item.get("snippet") or "").strip()
    if len(snippet) > 200:
        return snippet
    return raw or snippet


async def extract_content(items: list[dict]) -> list[Source]:
    tasks = [_extract_single(item) for item in items]
    raw: list[tuple[int, str, str, str]] = await asyncio.gather(*tasks)

    seen_domains: set[str] = set()
    result: list[Source] = []
    idx = 0

    for (url, title, text) in raw:
        if not text or len(text.strip()) < 200:
            continue
        from urllib.parse import urlparse

        domain = urlparse(url).netloc
        if domain in seen_domains:
            continue
        seen_domains.add(domain)

        result.append(Source(index=len(result), url=url, title=title, raw_content=text))
        idx += 1

    return result


async def _extract_single(item: dict) -> tuple[str, str, str]:
    url: str = item.get("url", "")
    title: str = item.get("title", "")
    text = _prefer_raw_content(item)

    if len(text) > 200:
        return url, title, text

    # Fallback: fetch directly
    try:
        text = await _fetch_url_text(url, timeout=10)
    except Exception as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        text = ""

    return url, title, text


async def _fetch_url_text(url: str, timeout: int = 10) -> str:
    text = await _fetch_with_trafilatura(url, timeout)
    if len(text) > 200:
        return text
    text = await _fetch_with_beautifulsoup(url, timeout)
    return text


async def _fetch_with_trafilatura(url: str, timeout: int = 10) -> str:
    import requests

    try:
        resp = await asyncio.to_thread(
            lambda: requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        )
        resp.raise_for_status()
    except Exception as exc:
        logger.debug("trafilatura requests fetch failed for %s: %s", url, exc)
        return ""

    import trafilatura

    try:
        text = await asyncio.to_thread(lambda: trafilatura.extract(resp.text))
        return (text or "").strip()
    except Exception as exc:
        logger.debug("trafilatura extract failed for %s: %s", url, exc)
        return ""


async def _fetch_with_beautifulsoup(url: str, timeout: int = 10) -> str:
    import requests
    from bs4 import BeautifulSoup

    try:
        resp = await asyncio.to_thread(
            lambda: requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        )
        resp.raise_for_status()
    except Exception as exc:
        logger.debug("BS4 requests fetch failed for %s: %s", url, exc)
        return ""

    try:
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator=" ", strip=True)
        return text
    except Exception as exc:
        logger.debug("BS4 parsing failed for %s: %s", url, exc)
        return ""


# ── Step 5: Synthesize answer ────────────────────────────────────────


SYNTHESIS_PROMPT = """\
You are a research synthesis assistant. Write a thorough answer to the \
original question using the provided sources. Every factual claim MUST \
be followed by a source tag like [1], [2] — the number is the source index.

Rules:
- Cite every claim with its source index.
- If multiple sources support a claim, list all: [1][3].
- Be objective, concise, and well-structured.

Original question: {query}

Sources:
{sources}

Write the answer now:"""


async def synthesize_answer(
    sources: list[Source], original_query: str, llm: LLMCaller
) -> DeepSearchResult:
    source_lines = "\n\n".join(
        f"[{s.index}] {s.title} ({s.url})\n{s.raw_content[:2000]}"
        for s in sources
    )

    prompt = (
        SYNTHESIS_PROMPT.replace("{query}", original_query)
        .replace("{sources}", source_lines)
    )

    answer_text = await llm(prompt)

    return DeepSearchResult(
        answer=answer_text,
        sources=[{"index": s.index, "url": s.url, "title": s.title} for s in sources],
    )


# ── Main entry point ─────────────────────────────────────────────────


async def deep_search(
    query: str,
    max_hops: int = 2,
    llm: LLMCaller | None = None,
) -> dict:
    if llm is None:
        llm = _stub_llm

    if not os.environ.get("TAVILY_API_KEY"):
        raise RuntimeError(
            "TAVILY_API_KEY environment variable is not set. "
            "Set it or add it to your .env file."
        )

    # Step 1
    sub_queries = await decompose_query(query, llm)
    logger.info("Decomposed into %d sub-queries: %s", len(sub_queries), sub_queries)

    all_sources: list[Source] = []

    for hop in range(max_hops):
        # Step 2
        search_map = await run_tavily_search(sub_queries)
        all_items: list[dict] = []
        for q in sub_queries:
            all_items.extend(search_map.get(q, []))

        if not all_items:
            logger.info("No results on hop %d, stopping", hop)
            break

        # Step 3 & 4
        sources = await extract_content(all_items)
        sources = [s for s in sources if s.index not in {ss.index for ss in all_sources}]
        # Re-index
        for i, s in enumerate(sources):
            s.index = i + len(all_sources)
        all_sources.extend(sources)

        logger.info("Hop %d: %d new sources (total %d)", hop, len(sources), len(all_sources))

        if hop + 1 < max_hops:
            # Generate follow-up queries from new sources for next hop
            from urllib.parse import urlparse

            new_domains = {urlparse(s.url).netloc for s in sources}
            followup_items = [s.raw_content[:2000] for s in sources]
            if followup_items:
                combined = "\n".join(followup_items)
                follow_prompt = (
                    "Based on these extracts, suggest 1-3 follow-up search queries "
                    f"to dig deeper. Return ONLY a JSON array of strings.\n\n{combined}"
                )
                raw_follow = await llm(follow_prompt)
                parsed = _try_parse_json_array(raw_follow)
                if parsed:
                    sub_queries = parsed[:3]
                    logger.info("Follow-up queries: %s", sub_queries)
                    continue

        break  # No more hops

    # Step 5
    result = await synthesize_answer(all_sources, query, llm)

    return {
        "answer": result.answer,
        "sources": result.sources,
    }


# ── CLI entry point ──────────────────────────────────────────────────


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    from dotenv import load_dotenv

    load_dotenv()

    import sys

    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "What are the latest advances in AI agents?"

    result = asyncio.run(deep_search(query, max_hops=1))
    print("\n" + "=" * 70)
    print("ANSWER")
    print("=" * 70)
    print(result["answer"])
    print("\n" + "=" * 70)
    print("SOURCES")
    print("=" * 70)
    for s in result["sources"]:
        print(f"  [{s['index']}] {s['title']}")
        print(f"       {s['url']}")
