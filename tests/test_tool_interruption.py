"""An interruption of a tool stops it: only a failure is run again.

`asyncio.CancelledError` (a stopped generation, a timeout, a client that disconnects) and
`KeyboardInterrupt` are not failures of the tool, and running the tool again would swallow them.
"""

import asyncio

import pytest

from gwenflow import ModelRetry, Tool


def test_a_keyboard_interrupt_is_not_retried():
    calls = []

    def interrupted() -> str:
        """Interrupted while it runs."""
        calls.append(1)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        Tool(interrupted).run()
    assert len(calls) == 1


def test_a_cancelled_async_tool_is_not_run_again():
    calls = []

    async def slow() -> str:
        """Longer than the caller waits."""
        calls.append(1)
        await asyncio.sleep(30)
        return "done"

    async def main() -> None:
        task = asyncio.create_task(Tool(slow).arun())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(task), timeout=5)

    asyncio.run(main())
    assert len(calls) == 1


def test_a_timeout_around_an_async_tool_stops_it():
    calls = []

    async def slow() -> str:
        """Longer than the caller waits."""
        calls.append(1)
        await asyncio.sleep(30)
        return "done"

    async def main() -> None:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(Tool(slow).arun(), timeout=0.05)

    asyncio.run(main())
    assert len(calls) == 1


def test_a_failure_is_still_retried_and_model_retry_is_not(monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda seconds: None)
    failures, requests = [], []

    def failing() -> str:
        """Fails every time."""
        failures.append(1)
        raise ValueError("down")

    def asking() -> str:
        """Sends the model back to work."""
        requests.append(1)
        raise ModelRetry("another city")

    with pytest.raises(ValueError):
        Tool(failing, max_retries=3).run()
    with pytest.raises(ModelRetry):
        Tool(asking, max_retries=3).run()
    assert (len(failures), len(requests)) == (3, 1)
