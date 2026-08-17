"""Deterministic source de-duplication utilities.

The analyst agent often receives multiple search results that point to the same
article (mirrors, syndication, redirects) or contain near-identical text. This
module removes such duplicates *before* the content is sent to the LLM, which
keeps token usage low and improves analysis quality.
"""

from __future__ import annotations

import logging
import re
from urllib.parse import urlparse, urlunparse

from tools.models import SearchResult

logger = logging.getLogger(__name__)


def normalize_url(url: str) -> str:
    """Normalise a URL for comparison (lowercase host, strip tracking params).

    Args:
        url: The raw URL.

    Returns:
        A canonical URL string.
    """
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return url.strip().lower()

    # Drop common tracking query parameters.
    tracking_params = {"utm_source", "utm_medium", "utm_campaign", "utm_term",
                       "utm_content", "gclid", "fbclid", "ref", "ref_src"}
    cleaned_query = "&".join(
        f"{k}={v}"
        for pair in (parsed.query.split("&") if parsed.query else [])
        for k, _, v in [pair.partition("=")]
        if k and k.lower() not in tracking_params
    )

    # Remove a trailing slash from the path for consistency.
    path = parsed.path
    if path == "/" or not path:
        path = ""
    elif path.endswith("/"):
        path = path.rstrip("/")

    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), path, "", cleaned_query, ""))


def _tokenize(text: str) -> set[str]:
    """Lowercase alphanumeric token set used for Jaccard similarity."""
    return {tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) > 2}


def jaccard_similarity(a: str, b: str) -> float:
    """Compute the Jaccard similarity between two text blobs.

    Args:
        a: First text.
        b: Second text.

    Returns:
        Similarity in ``[0.0, 1.0]``.
    """
    set_a = _tokenize(a)
    set_b = _tokenize(b)
    if not set_a or not set_b:
        return 0.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)


def deduplicate(
    results: list[SearchResult],
    *,
    threshold: float = 0.85,
) -> list[SearchResult]:
    """Remove duplicate / near-duplicate search results.

    Two results are considered duplicates when:
      - their normalised URLs match exactly, **or**
      - their content Jaccard similarity is at or above ``threshold``.

    The first occurrence of each unique source is kept.

    Args:
        results:   Raw search results (order preserved).
        threshold: Content similarity threshold for near-duplicates.

    Returns:
        A de-duplicated list of :class:`SearchResult`.
    """
    seen_urls: set[str] = set()
    unique: list[SearchResult] = []

    for result in results:
        norm_url = normalize_url(result.url)

        # Exact-URL duplicate.
        if norm_url in seen_urls:
            logger.debug("Duplicate URL dropped: %s", result.url)
            continue

        # Near-duplicate content check against already-kept sources.
        is_dup = any(
            jaccard_similarity(result.content, kept.content) >= threshold
            for kept in unique
        )
        if is_dup:
            logger.debug("Near-duplicate content dropped: %s", result.url)
            continue

        seen_urls.add(norm_url)
        unique.append(result)

    logger.info(
        "Deduplication: %d -> %d sources (threshold=%.2f).",
        len(results),
        len(unique),
        threshold,
    )
    return unique
