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

"""Save a construction snapshot and its input audit from an offline build."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from nemo_rl.data.energon.startup_optimizations.metadata_snapshot import MetadataCapture


def _write_atomic(path: Path, payload: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def capture_metadata(output: str | Path, recipe_identity: str) -> Iterator[None]:
    """Capture one offline loader build and publish its snapshot and audit.

    After the context body succeeds, write the snapshot to ``output`` and its
    audit beside it with ``.audit.json`` appended to the full filename.
    The snapshot stores ``recipe_identity``, which replay must match.

    Raises:
        FileNotFoundError: If the output directory does not exist.
        ValueError: If the captured contents or snapshot package exceeds its limit.
    """
    output = Path(output)
    if not output.parent.is_dir():
        raise FileNotFoundError(
            f"Snapshot output directory does not exist: {output.parent}"
        )
    capture = MetadataCapture(recipe_identity, audit_paths=True)
    with capture.activate():
        yield

    package = capture.package()
    package.document()
    _write_atomic(output, package.payload)
    audit = {
        "snapshot_sha256": package.sha256,
        "recipe_identity": recipe_identity,
        "calls": capture.calls,
        "audit": capture.audit,
        "captured_bytes": capture.captured_bytes,
        "package_bytes": len(package.payload),
        "capture_seconds": capture.seconds,
    }
    _write_atomic(
        output.with_name(f"{output.name}.audit.json"),
        (json.dumps(audit, indent=2) + "\n").encode(),
    )
