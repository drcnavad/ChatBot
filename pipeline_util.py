"""Shared pipeline helpers (timeouts / retries) used by support notebooks and scripts."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout


def is_rate_limited(e) -> bool:
    """True for an API quota / rate-limit error (NewsAPI rateLimited, HTTP 429, Too Many Requests)."""
    t = f"{type(e).__name__} {e}".lower()
    return any(k in t for k in ("ratelimited", "rate limit", "rate_limit", "429", "too many requests"))


def call_with_timeout(fn, timeout=120):
    """Run fn() with a hard timeout so a hung API call can't freeze the pipeline."""
    ex = ThreadPoolExecutor(max_workers=1)
    try:
        return ex.submit(fn).result(timeout=timeout)
    finally:
        ex.shutdown(wait=False)


def with_retries(fn, tries=3, base_wait=2, timeout=120):
    """Call fn(); retry transient failures with exponential backoff, re-raise the last error.
    Each attempt is capped at `timeout` seconds. Rate limits are never retried."""
    for attempt in range(tries):
        try:
            return call_with_timeout(fn, timeout=timeout)
        except FuturesTimeout:
            if attempt == tries - 1:
                raise TimeoutError(f"API call timed out after {timeout}s (attempt {attempt + 1}/{tries})")
            time.sleep(base_wait * 2 ** attempt)
        except Exception as e:
            if attempt == tries - 1 or is_rate_limited(e) or "maximumResultsReached" in str(e):
                raise
            time.sleep(base_wait * 2 ** attempt)
