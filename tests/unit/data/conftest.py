"""Runtime contexts for focused Energon task-encoder tests."""

from collections.abc import Iterator
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from megatron.energon.cache.no_cache import NoCachePool


@pytest.fixture
def energon_worker_context(monkeypatch: pytest.MonkeyPatch) -> Iterator["NoCachePool"]:
    # Energon is optional for other data tests; load it only for this fixture.
    from megatron.energon import WorkerConfig
    from megatron.energon.cache.no_cache import NoCachePool

    cache_pool = NoCachePool()
    monkeypatch.setattr(WorkerConfig, "_cache_pool", cache_pool)
    worker = WorkerConfig(rank=0, world_size=1, num_workers=0)
    worker.worker_activate(0, cache_pool=cache_pool)
    try:
        yield cache_pool
    finally:
        worker.worker_deactivate()
        cache_pool.close()
