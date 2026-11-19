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

"""Construction snapshot configuration and validation without Energon."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from nemo_rl.data.energon.config import (
    EnergonConstructionSnapshotConfig,
    EnergonLoaderConfig,
    EnergonSourceConfig,
)
from nemo_rl.data.energon.startup_optimizations.capture_metadata import capture_metadata
from nemo_rl.data.energon.startup_optimizations.metadata_snapshot import (
    ConstructionSnapshot,
    MetadataCapture,
    construction_recipe_identity,
    replay_metadata,
)


def test_identity_ignores_snapshot_selection_but_not_source_or_workers() -> None:
    loader = EnergonLoaderConfig(model_family="qwen", num_workers=4)
    source = {"path": "/recipe.yaml", "split": "train"}
    data = {"train": source, "energon": loader}
    identity = construction_recipe_identity(data)
    loader.construction_snapshot = EnergonConstructionSnapshotConfig(mode="auto")
    assert construction_recipe_identity(data) == identity
    loader.num_workers = 1
    assert construction_recipe_identity(data) != identity
    loader.num_workers = 4
    source["path"] = "/new-recipe.yaml"
    assert construction_recipe_identity(data) != identity


def test_snapshot_written_with_dict_source_can_be_read_with_model_source(
    tmp_path: Path,
) -> None:
    loader = EnergonLoaderConfig(model_family="qwen")
    source = EnergonSourceConfig(
        path="/recipe.yaml", split="train", virtual_epoch_length=10
    )
    capture_identity = construction_recipe_identity(
        {"train": source.model_dump(exclude_unset=True), "energon": loader}
    )
    package = MetadataCapture(capture_identity).package()
    path = tmp_path / "snapshot.json"
    path.write_bytes(package.payload)

    job_identity = construction_recipe_identity({"train": source, "energon": loader})
    assert (
        ConstructionSnapshot.read(
            str(path), sha256=package.sha256, recipe_identity=job_identity
        )
        == package
    )


def test_offline_capture_rejects_missing_output_directory(tmp_path: Path) -> None:
    output = tmp_path / "missing" / "snapshot.json"
    with pytest.raises(FileNotFoundError, match="Snapshot output directory"):
        with capture_metadata(output, recipe_identity="offline"):
            pytest.fail("Capture started before checking the output directory")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "provided", "path": "/snapshot"},
        {"mode": "auto", "path": "/snapshot", "sha256": "a" * 64},
        {"mode": "provided", "path": "/snapshot", "sha256": "bad"},
        {"mode": "provided", "path": "/snapshot", "sha256": "A" * 64},
        {"mode": "auto", "recipe_identity": ""},
    ],
)
def test_snapshot_selection_rejects_inconsistent_options(
    kwargs: dict[str, Any],
) -> None:
    with pytest.raises(ValueError):
        EnergonConstructionSnapshotConfig(**kwargs)


@pytest.mark.parametrize("error", ["SHA256", "recipe identity", "format"])
def test_invalid_snapshot_rejected_before_import(
    error: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = MetadataCapture("id").package()
    payload, digest, identity = package.payload, package.sha256, package.recipe_identity
    if error == "SHA256":
        digest = "0" * 64
    elif error == "recipe identity":
        identity = "different"
    else:
        document = json.loads(payload)
        document["format_version"] = 2
        payload = json.dumps(document).encode()
        digest = hashlib.sha256(payload).hexdigest()

    def unexpected_import() -> None:
        pytest.fail("Invalid package reached the Energon import")

    monkeypatch.setattr(
        "nemo_rl.data.energon.startup_optimizations.metadata_snapshot.load_replay_api",
        unexpected_import,
    )
    with pytest.raises(ValueError, match=error):
        with replay_metadata(ConstructionSnapshot(payload, digest, identity)):
            pytest.fail("Invalid package reached construction")


def test_provided_snapshot_enforces_package_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = MetadataCapture("id").package()
    path = tmp_path / "snapshot.json"
    path.write_bytes(package.payload)
    assert (
        ConstructionSnapshot.read(
            str(path), sha256=package.sha256, recipe_identity="id"
        )
        == package
    )
    monkeypatch.setattr(
        "nemo_rl.data.energon.startup_optimizations.metadata_snapshot.MAX_PACKAGE_BYTES",
        len(package.payload) - 1,
    )
    with pytest.raises(ValueError, match="exceeds"):
        ConstructionSnapshot.read(
            str(path), sha256=package.sha256, recipe_identity="id"
        )
