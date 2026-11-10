"""Regression coverage for the local multi-process test fixture."""

from pathlib import Path
from typing import Callable
from unittest.mock import Mock
from urllib.parse import urlparse

import pytest
import torch
import torch.distributed as dist

from tests.unit import conftest


@pytest.mark.parametrize("spawn_fails", [False, True])
def test_runner_uses_fresh_rendezvous_and_cleans_up(
    distributed_test_runner: Callable,
    monkeypatch: pytest.MonkeyPatch,
    spawn_fails: bool,
) -> None:
    paths: list[Path] = []

    def spawn(fn: Callable, *, args: tuple, nprocs: int, join: bool) -> None:
        assert fn is conftest._distributed_test_wrapper
        _, world_size, init_method, backend = args
        assert world_size == nprocs == 2
        assert join and backend == "gloo"
        uri = urlparse(init_method)
        assert uri.scheme == "file"
        path = Path(uri.path)
        assert path.parent.is_dir()
        assert not path.exists()
        paths.append(path)
        if spawn_fails:
            raise RuntimeError("spawn failed")

    monkeypatch.setattr(conftest.mp, "spawn", spawn)
    for _ in range(2):
        if spawn_fails:
            with pytest.raises(RuntimeError, match="spawn failed"):
                distributed_test_runner(Mock(), world_size=2, backend="gloo")
        else:
            distributed_test_runner(Mock(), world_size=2, backend="gloo")

    assert len(set(paths)) == 2
    assert all(not path.parent.exists() for path in paths)


def test_runner_preserves_initialization_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = RuntimeError("rendezvous failed")
    monkeypatch.setattr(dist, "init_process_group", Mock(side_effect=error))
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    destroy = Mock()
    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    test_fn = Mock()

    with pytest.raises(RuntimeError, match="rendezvous failed") as caught:
        conftest._distributed_test_wrapper(
            0, test_fn, 2, "file:///unused/store", "gloo"
        )

    assert caught.value is error
    test_fn.assert_not_called()
    destroy.assert_not_called()


def test_runner_cleans_up_after_test_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(conftest, "_setup_distributed", Mock())
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    destroy = Mock()
    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    error = RuntimeError("test failed")

    with pytest.raises(RuntimeError, match="test failed") as caught:
        conftest._distributed_test_wrapper(
            0, Mock(side_effect=error), 2, "file:///unused/store", "gloo"
        )

    assert caught.value is error
    destroy.assert_called_once_with()


def _all_reduce_on_cpu(rank: int, world_size: int) -> None:
    value = torch.tensor(rank + 1)
    dist.all_reduce(value)
    assert value.item() == world_size * (world_size + 1) // 2


def test_runner_reinitializes_with_gloo(distributed_test_runner: Callable) -> None:
    for _ in range(2):
        distributed_test_runner(_all_reduce_on_cpu, world_size=2, backend="gloo")
