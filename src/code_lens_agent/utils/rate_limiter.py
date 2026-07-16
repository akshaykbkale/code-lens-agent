from __future__ import annotations

import asyncio
import time


class AsyncRateLimiter:
    """Token-bucket style async rate limiter for API calls.

    Enforces a minimum interval between requests based on a
    requests-per-minute (RPM) limit.
    """

    def __init__(self, rpm: int) -> None:
        if rpm <= 0:
            raise ValueError(f"RPM must be positive, got {rpm}")
        self.rpm = rpm
        self.min_interval: float = 60.0 / rpm
        self._last_call: float = 0.0
        self._lock: asyncio.Lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until the rate limit allows the next call."""
        async with self._lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last_call)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()
