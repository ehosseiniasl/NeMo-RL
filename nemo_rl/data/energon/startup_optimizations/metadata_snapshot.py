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

"""In-memory capture and replay of immutable loader construction metadata."""

import base64
import hashlib
import io
import json
import logging
import time
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Iterator
from unittest.mock import patch

if TYPE_CHECKING:
    from megatron.energon.epathlib import EPath
    from megatron.energon.epathlib.metadata_snapshot import MetadataSnapshot

from nemo_rl.data.energon.config import EnergonLoaderConfig, EnergonSourceConfig

logger = logging.getLogger(__name__)
MAX_CONTENT_BYTES = 64 * 1024 * 1024
MAX_PACKAGE_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class ConstructionSnapshot:
    """Immutable Ray-serializable package compatible with Energon #342."""

    payload: bytes
    sha256: str
    recipe_identity: str

    @classmethod
    def read(
        cls, path: str, *, sha256: str, recipe_identity: str
    ) -> "ConstructionSnapshot":
        """Read a user-selected package once on the controller."""
        with Path(path).open("rb") as stream:
            payload = stream.read(MAX_PACKAGE_BYTES + 1)
        package = cls(payload, sha256, recipe_identity)
        package.document()
        return package

    def document(self) -> dict[str, Any]:
        """Validate integrity and identity before any loader uses the package."""
        if len(self.payload) > MAX_PACKAGE_BYTES:
            raise ValueError("Construction snapshot exceeds 128 MiB.")
        if hashlib.sha256(self.payload).hexdigest() != self.sha256:
            raise ValueError("Construction snapshot SHA256 mismatch.")
        document = json.loads(self.payload)
        if document["format_version"] != 1:
            raise ValueError("Unsupported construction snapshot format.")
        if document["recipe_identity"] != self.recipe_identity:
            raise ValueError("Construction snapshot recipe identity mismatch.")
        return document

    def verify_inputs(self) -> None:
        """Check recorded metadata contents and JSONL sizes outside replay."""
        # The controller can validate the package without importing Energon.
        from megatron.energon.epathlib import EPath

        started = time.monotonic()
        document = self.document()
        for path, encoded in document["contents"].items():
            expected = base64.b64decode(encoded, validate=True)
            try:
                with EPath(path).open("rb") as stream:
                    actual = stream.read(len(expected) + 1)
            except FileNotFoundError as error:
                raise ValueError(
                    f"Construction snapshot is stale: {path} is missing."
                ) from error
            if actual != expected:
                raise ValueError(f"Construction snapshot is stale: {path} changed.")

        for path, expected_size in document["jsonl_sizes"].items():
            try:
                actual_size = EPath(path).size()
            except FileNotFoundError as error:
                raise ValueError(
                    f"Construction snapshot is stale: {path} is missing."
                ) from error
            if actual_size != expected_size:
                raise ValueError(
                    f"Construction snapshot is stale: {path} size changed "
                    f"from {expected_size} to {actual_size} bytes."
                )

        logger.info(
            "Construction snapshot verification: seconds=%.3f contents=%d jsonl_files=%d",
            time.monotonic() - started,
            len(document["contents"]),
            len(document["jsonl_sizes"]),
        )


def construction_recipe_identity(data_config: Mapping[str, Any]) -> str:
    """Identify construction inputs without coupling them to rank placement."""
    loader = EnergonLoaderConfig.model_validate(data_config["energon"])
    source = EnergonSourceConfig.model_validate(data_config["train"]).model_dump(
        mode="json"
    )
    description = {
        "source": source,
        "energon": loader.model_dump(mode="json", exclude={"construction_snapshot"}),
    }
    return hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()


class MetadataCapture:
    """Capture one constructor's YAML/JSON reads, path checks and index sizes."""

    def __init__(
        self,
        recipe_identity: str,
        *,
        audit_paths: bool = False,
        allow_partial: bool = False,
    ) -> None:
        self.recipe_identity = recipe_identity
        self._audit_paths = audit_paths
        self._allow_partial = allow_partial
        self.audit: dict[str, dict[str, str | int | bool]] = {}
        self.calls = dict.fromkeys(("open", "is_file", "size", "jsonl_size"), 0)
        self.seconds = 0.0
        self.contents: dict[str, bytes] = {}
        self.checks: dict[str, bool] = {}
        self.sizes: dict[str, int] = {}
        self.jsonl_sizes: dict[str, int] = {}
        self.captured_bytes = 0

    def _record_path(self, path: "EPath") -> None:
        if not self._audit_paths:
            return
        key = str(path)
        if key in self.audit or not path.is_local():
            return
        local = path.local_path()
        try:
            stat = local.stat()
        except FileNotFoundError:
            self.audit[key] = {"path": str(local), "missing": True}
        else:
            self.audit[key] = {
                "path": str(local),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }

    @contextmanager
    def activate(self) -> Iterator[None]:
        """Record Energon metadata queries during loader construction.

        Capture records YAML and JSON reads, file checks and sizes, and JSONL
        index sizes, then restores the original methods on exit. With
        ``allow_partial`` enabled, a file that would exceed the contents budget is
        logged and read from storage. Otherwise capture raises ``ValueError``.
        """
        # Energon is optional in the controller/main environment.
        from megatron.energon.epathlib import EPath
        from megatron.energon.flavors.jsonl.ijsonl import IJsonlIndexReader

        original_open, original_check, original_size = (
            EPath.open,
            EPath.is_file,
            EPath.size,
        )
        original_jsonl_size = IJsonlIndexReader.size
        started = time.monotonic()
        skipped_contents: set[str] = set()

        def opened(
            path: "EPath",
            mode: str = "r",
            block_size: int | None = None,
            prefetch_file: bool = False,
        ) -> IO:
            self.calls["open"] += 1
            key = str(path)
            if (
                mode in ("r", "rb")
                and key not in skipped_contents
                and Path(key).suffix in (".yaml", ".yml", ".json")
            ):
                if key not in self.contents:
                    remaining = MAX_CONTENT_BYTES - self.captured_bytes
                    with original_open(
                        path, "rb", block_size=block_size, prefetch_file=prefetch_file
                    ) as stream:
                        payload = stream.read(remaining + 1)
                    if len(payload) > remaining:
                        if not self._allow_partial:
                            raise ValueError(
                                "Construction metadata capture exceeded 64 MiB."
                            )
                        skipped_contents.add(key)
                        logger.warning(
                            "Construction metadata capture budget of %d bytes would "
                            "be exceeded by %s; reading it from storage.",
                            MAX_CONTENT_BYTES,
                            key,
                        )
                        return original_open(
                            path,
                            mode,
                            block_size=block_size,
                            prefetch_file=prefetch_file,
                        )
                    self.captured_bytes += len(payload)
                    self.contents[key] = payload
                    self._record_path(path)
                stream = io.BytesIO(self.contents[key])
                return stream if mode == "rb" else io.TextIOWrapper(stream)
            return original_open(
                path, mode, block_size=block_size, prefetch_file=prefetch_file
            )

        def is_file(path: "EPath") -> bool:
            self.calls["is_file"] += 1
            result = original_check(path)
            self.checks[str(path)] = result
            self._record_path(path)
            return result

        def size(path: "EPath") -> int:
            self.calls["size"] += 1
            result = original_size(path)
            self.sizes[str(path)] = result
            self._record_path(path)
            return result

        def jsonl_size(path: "EPath") -> int:
            self.calls["jsonl_size"] += 1
            result = original_jsonl_size(path)
            self.jsonl_sizes[str(path)] = result
            return result

        with (
            patch.object(EPath, "open", opened),
            patch.object(EPath, "is_file", is_file),
            patch.object(EPath, "size", size),
            patch.object(IJsonlIndexReader, "size", staticmethod(jsonl_size)),
        ):
            yield
        self.seconds = time.monotonic() - started
        logger.info(
            "Construction snapshot capture: seconds=%.3f contents=%d checks=%d sizes=%d jsonl_sizes=%d bytes=%d",
            self.seconds,
            len(self.contents),
            len(self.checks),
            len(self.sizes),
            len(self.jsonl_sizes),
            self.captured_bytes,
        )

    def package(self) -> ConstructionSnapshot:
        """Seal completed capture for distribution through Ray."""
        document = {
            "format_version": 1,
            "recipe_identity": self.recipe_identity,
            "contents": {
                k: base64.b64encode(v).decode("ascii") for k, v in self.contents.items()
            },
            "file_checks": self.checks,
            "sizes": self.sizes,
            "jsonl_sizes": self.jsonl_sizes,
        }
        payload = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
        return ConstructionSnapshot(
            payload, hashlib.sha256(payload).hexdigest(), self.recipe_identity
        )


def load_replay_api() -> tuple[
    type["MetadataSnapshot"],
    Callable[["MetadataSnapshot"], AbstractContextManager[None]],
]:
    """Load the optional Energon replay API or report an incompatible build."""
    module = "megatron.energon.epathlib.metadata_snapshot"
    # Energon is optional outside the worker environment.
    try:
        from megatron.energon.epathlib.metadata_snapshot import (
            MetadataSnapshot,
            use_metadata_snapshot,
        )
    except ImportError as error:
        if error.name is None or not (
            error.name == module
            or (
                isinstance(error, ModuleNotFoundError)
                and module.startswith(f"{error.name}.")
            )
        ):
            raise
        raise RuntimeError(
            "Construction snapshot replay requires Megatron-Energon's metadata "
            "snapshot API (PR #342). Install a compatible Energon build."
        ) from error
    return MetadataSnapshot, use_metadata_snapshot


@contextmanager
def replay_metadata(package: ConstructionSnapshot) -> Iterator[None]:
    """Replay recorded construction queries; unknown paths retain backend access.

    Exit this context before creating the loader iterator. Energon uses
    ``fork`` for its loader workers, so a worker started inside the context
    inherits the active snapshot and can keep serving cached metadata for its
    lifetime. Use ``defer_iterator`` when building a worker's SFT loader inside
    the context.
    """
    document = package.document()
    snapshot_type, use_metadata_snapshot = load_replay_api()
    snapshot = snapshot_type(
        recipe_identity=package.recipe_identity,
        contents={
            key: base64.b64decode(value, validate=True)
            for key, value in document["contents"].items()
        },
        file_checks=document["file_checks"],
        sizes=document["sizes"],
        jsonl_sizes=document["jsonl_sizes"],
    )
    started = time.monotonic()
    # Count misses so rank-specific discovery remains visible in smoke tests.
    from megatron.energon.epathlib import EPath
    from megatron.energon.flavors.jsonl.ijsonl import IJsonlIndexReader

    counts = {
        "open_hit": 0,
        "open_miss": 0,
        "check_hit": 0,
        "check_miss": 0,
        "size_hit": 0,
        "size_miss": 0,
        "jsonl_hit": 0,
        "jsonl_miss": 0,
    }
    original_open, original_check, original_size = EPath.open, EPath.is_file, EPath.size
    original_jsonl_size = IJsonlIndexReader.size

    def opened(
        path: "EPath",
        mode: str = "r",
        block_size: int | None = None,
        prefetch_file: bool = False,
    ) -> IO:
        hit = mode in ("r", "rb") and str(path) in snapshot.contents
        counts["open_hit" if hit else "open_miss"] += 1
        return original_open(
            path, mode, block_size=block_size, prefetch_file=prefetch_file
        )

    def is_file(path: "EPath") -> bool:
        counts["check_hit" if str(path) in snapshot.file_checks else "check_miss"] += 1
        return original_check(path)

    def size(path: "EPath") -> int:
        counts["size_hit" if str(path) in snapshot.sizes else "size_miss"] += 1
        return original_size(path)

    def jsonl_size(path: "EPath") -> int:
        counts["jsonl_hit" if str(path) in snapshot.jsonl_sizes else "jsonl_miss"] += 1
        return original_jsonl_size(path)

    with (
        use_metadata_snapshot(snapshot),
        patch.object(EPath, "open", opened),
        patch.object(EPath, "is_file", is_file),
        patch.object(EPath, "size", size),
        patch.object(IJsonlIndexReader, "size", staticmethod(jsonl_size)),
    ):
        yield
    logger.info(
        "Construction snapshot replay: sha256=%s seconds=%.3f queries=%s",
        package.sha256,
        time.monotonic() - started,
        counts,
    )
