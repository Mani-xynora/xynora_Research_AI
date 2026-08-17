from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, ParamSpec, TypeVar

from agents.state import ResearchState

P = ParamSpec("P")
R = TypeVar("R")

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    def __init__(self, name: str) -> None:
        self.name: str = name
        logger.info("Agent '%s' initialised.", self.name)

    @abstractmethod
    def run(self, state: ResearchState) -> ResearchState:
        raise NotImplementedError

    @staticmethod
    def _run_with_retry(
        func: Callable[P, R],
        *args: P.args,
        max_retries: int = 3,
        delay: float = 1.0,
        backoff: float = 2.0,
        exceptions: tuple[type[Exception], ...] = (Exception,),
        **kwargs: P.kwargs,
    ) -> R:
        last_exc: Exception | None = None
        wait = delay
        for attempt in range(1, max_retries + 1):
            try:
                return func(*args, **kwargs)
            except exceptions as e:
                last_exc = e
                if attempt < max_retries:
                    logger.warning(
                        "[Retry %s/%s] %s failed: %s. Retrying in %.1fs.",
                        attempt, max_retries, getattr(func, "__name__", str(func)), e, wait,
                    )
                    time.sleep(wait)
                    wait *= backoff
        raise RetryExhausted(
            f"{getattr(func, '__name__', str(func))} failed after {max_retries} attempts"
        ) from last_exc

    @staticmethod
    async def _run_with_retry_async(
        coro_factory: Callable[..., Any],
        *args: Any,
        max_retries: int = 3,
        delay: float = 1.0,
        backoff: float = 2.0,
        exceptions: tuple[type[Exception], ...] = (Exception,),
        **kwargs: Any,
    ) -> Any:
        last_exc: Exception | None = None
        wait = delay
        name = getattr(coro_factory, "__name__", str(coro_factory))
        for attempt in range(1, max_retries + 1):
            try:
                return await coro_factory(*args, **kwargs)
            except exceptions as e:
                last_exc = e
                if attempt < max_retries:
                    logger.warning(
                        "[Retry %s/%s] %s failed: %s. Retrying in %.1fs.",
                        attempt, max_retries, name, e, wait,
                    )
                    await asyncio.sleep(wait)
                    wait *= backoff
        raise RetryExhausted(f"{name} failed after {max_retries} attempts") from last_exc


class RetryExhausted(Exception):
    pass