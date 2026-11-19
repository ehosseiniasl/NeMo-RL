# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Construction replay against real Energon paths and index readers."""

import json
import struct
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("megatron.energon")

pytestmark = pytest.mark.mcore

from megatron.energon.epathlib import EPath
from megatron.energon.flavors.jsonl.ijsonl import IJsonlIndexReader

from nemo_rl.data.energon.startup_optimizations.capture_metadata import capture_metadata
from nemo_rl.data.energon.startup_optimizations.metadata_snapshot import (
    ConstructionSnapshot,
    MetadataCapture,
    replay_metadata,
)


@pytest.fixture
def active_snapshot() -> Callable[[], object]:
    # Import after collection so a missing snapshot API fails in the mcore lane.
    from megatron.energon.epathlib.metadata_snapshot import active_snapshot

    return active_snapshot


def test_capture_replay_survives_removed_metadata_and_preserves_fallback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    active_snapshot: Callable[[], object],
) -> None:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("datasets: []\n")
    jsonl = tmp_path / "samples.jsonl"
    jsonl.write_text('{"text":"a"}\n')
    idx = tmp_path / "samples.jsonl.idx"
    idx.write_bytes(struct.pack("QQ", 0, jsonl.stat().st_size))
    initially_missing = tmp_path / "absent.json"
    missing = EPath(str(initially_missing))
    path, rows = EPath(str(recipe)), EPath(str(jsonl))
    original_open = EPath.open
    capture = MetadataCapture("recipe-v1")
    with capture.activate():
        assert path.open().read() == "datasets: []\n"
        assert path.open("rb").read() == b"datasets: []\n"
        assert path.is_file()
        size = path.size()
        assert not missing.is_file()
        index_size = IJsonlIndexReader.size(rows)
    package = capture.package()
    assert EPath.open is original_open
    recipe.unlink()
    idx.unlink()
    initially_missing.write_text("{}")
    unknown = tmp_path / "other.yaml"
    unknown.write_text("fresh")
    with caplog.at_level("INFO"), replay_metadata(package):
        assert path.open().read() == "datasets: []\n"
        assert path.is_file() and path.size() == size
        assert not missing.is_file()
        assert IJsonlIndexReader.size(rows) == index_size
        assert EPath(str(unknown)).open().read() == "fresh"
        # Dataset rows remain ordinary backend reads, not snapshot payloads.
        assert rows.open().read() == '{"text":"a"}\n'
    (counts,) = (
        record.args[-1]
        for record in caplog.records
        if record.msg.startswith("Construction snapshot replay:")
    )
    assert counts["open_hit"] > 0
    assert counts["jsonl_hit"] > 0
    assert counts["open_miss"] > 0
    assert active_snapshot() is None
    assert EPath.open is original_open
    assert not path.is_file()
    assert missing.is_file()


def test_offline_snapshot_replays_through_runtime_package(tmp_path):
    source = tmp_path / "recipe.yaml"
    source.write_text("datasets: []\n")
    output = tmp_path / "snapshot.json"
    source_path = EPath(str(source))
    with capture_metadata(str(output), recipe_identity="offline"):
        assert source_path.open().read() == "datasets: []\n"
        assert source_path.is_file()

    audit = json.loads((tmp_path / "snapshot.json.audit.json").read_text())
    assert audit["audit"][str(source_path)]["size"] == source.stat().st_size
    source.unlink()
    package = ConstructionSnapshot.read(
        str(output), sha256=audit["snapshot_sha256"], recipe_identity="offline"
    )
    with replay_metadata(package):
        assert source_path.open().read() == "datasets: []\n"
        assert source_path.is_file()
    assert not source_path.is_file()


def test_offline_snapshots_with_same_stem_keep_separate_audits(tmp_path: Path) -> None:
    for split in ("train", "val"):
        with capture_metadata(tmp_path / f"snapshot.{split}", recipe_identity=split):
            pass

    for split in ("train", "val"):
        audit = json.loads((tmp_path / f"snapshot.{split}.audit.json").read_text())
        ConstructionSnapshot.read(
            str(tmp_path / f"snapshot.{split}"),
            sha256=audit["snapshot_sha256"],
            recipe_identity=split,
        )


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("recipe", r"recipe\.yaml changed"),
        ("jsonl", r"samples\.jsonl size changed"),
        ("missing", r"recipe\.yaml is missing"),
    ],
)
def test_provided_snapshot_verifies_live_inputs(
    tmp_path: Path, change: str, error: str
) -> None:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("datasets: [old]\n")
    rows = tmp_path / "samples.jsonl"
    sample = '{"text":"a"}\n'
    rows.write_text(sample)
    rows.with_suffix(".jsonl.idx").write_bytes(
        struct.pack("QQ", 0, rows.stat().st_size)
    )

    capture = MetadataCapture("id")
    with capture.activate():
        with EPath(str(recipe)).open() as stream:
            assert stream.read() == "datasets: [old]\n"
        assert IJsonlIndexReader.size(EPath(str(rows))) == rows.stat().st_size
    package = capture.package()
    package.verify_inputs()

    if change == "recipe":
        recipe.write_text("datasets: [new]\n")
    elif change == "jsonl":
        rows.write_text(sample * 2)
    else:
        recipe.unlink()
    with pytest.raises(ValueError, match=f"Construction snapshot is stale: .*{error}"):
        package.verify_inputs()


def test_capture_and_replay_restore_hooks_after_exception(
    active_snapshot: Callable[[], object],
) -> None:
    original_open = EPath.open
    capture = MetadataCapture("id")
    with pytest.raises(RuntimeError, match="constructor"):
        with capture.activate():
            raise RuntimeError("constructor failed")
    assert EPath.open is original_open
    with pytest.raises(RuntimeError, match="replay"):
        with replay_metadata(capture.package()):
            raise RuntimeError("replay failed")
    assert active_snapshot() is None and EPath.open is original_open


def test_offline_capture_rejects_metadata_over_budget(tmp_path: Path) -> None:
    path = tmp_path / "large.json"
    path.write_text("12345")
    original_open = EPath.open
    with patch(
        "nemo_rl.data.energon.startup_optimizations.metadata_snapshot.MAX_CONTENT_BYTES",
        4,
    ):
        with pytest.raises(ValueError, match="capture exceeded"):
            with MetadataCapture("id").activate():
                EPath(str(path)).open().read()
    assert EPath.open is original_open


def test_auto_capture_skips_over_budget_file_and_keeps_remaining_budget(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "nemo_rl.data.energon.startup_optimizations.metadata_snapshot.MAX_CONTENT_BYTES",
        4,
    )
    large = tmp_path / "large.json"
    small = tmp_path / "small.json"
    large.write_text("12345")
    small.write_text("1234")
    capture = MetadataCapture("id", allow_partial=True)

    with capture.activate():
        with EPath(str(large)).open() as stream:
            assert stream.read() == "12345"
        with EPath(str(large)).open("rb") as stream:
            assert stream.read() == b"12345"
        with EPath(str(small)).open() as stream:
            assert stream.read() == "1234"

    assert caplog.text.count("reading it from storage") == 1
    package = capture.package()
    small.unlink()
    large.write_text("123456")
    with replay_metadata(package):
        with EPath(str(large)).open() as stream:
            assert stream.read() == "123456"
        with EPath(str(small)).open() as stream:
            assert stream.read() == "1234"
