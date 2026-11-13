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

"""policy.megatron_cfg.mimo.video_temporal_compression: the block and how setup applies it.

The block sets the NM4 video tubelet size T and the lazy init of the video patch
embedder. It goes on the in-memory HF configs and the import bridge, because
hf_config_overrides cannot add a key that the HF config class does not declare.
"""

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import yaml
from pydantic import ValidationError

from nemo_rl.models.megatron.mimo import MIMOSFTConfig
from nemo_rl.models.megatron.nm4_video_temporal_compression import (
    VideoTemporalCompressionConfig,
    resolve_video_temporal_compression,
)

# ---------------------------------------------------------------------------
# Config block (no Megatron needed)
# ---------------------------------------------------------------------------


def _with_block(raw: Any) -> dict[str, Any]:
    """A policy config whose MIMO block carries ``raw`` as the video block."""
    return {
        "megatron_cfg": {"mimo": {"parallelism": {}, "video_temporal_compression": raw}}
    }


@pytest.mark.parametrize(
    "policy",
    [
        {},
        {"megatron_cfg": {}},
        {"megatron_cfg": {"mimo": {"parallelism": {}}}},
        _with_block(None),
    ],
)
def test_absent_block_means_no_change(policy: dict[str, Any]) -> None:
    assert resolve_video_temporal_compression(policy) is None


def test_block_resolves_from_a_parsed_mimo_config() -> None:
    mimo = MIMOSFTConfig.model_validate(
        {"parallelism": {}, "video_temporal_compression": {"temporal_patch_size": 2}}
    )
    video_tc = resolve_video_temporal_compression({"megatron_cfg": {"mimo": mimo}})
    assert video_tc == VideoTemporalCompressionConfig(temporal_patch_size=2)


def test_t2_is_opt_in() -> None:
    """The MIMO block has no video block unless the config sets one: T=1."""
    assert MIMOSFTConfig(parallelism={}).video_temporal_compression is None


# ---------------------------------------------------------------------------
# HF config helpers
# ---------------------------------------------------------------------------


class _StrictConfig:
    """Stands in for a @strict HF config: assigning an undeclared field raises."""

    _FIELDS = frozenset({"hidden_size"})

    def __init__(self) -> None:
        self.hidden_size = 8

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in self._FIELDS:
            raise TypeError(f"{name} is not a field of _StrictConfig")
        object.__setattr__(self, name, value)


class _DroppingConfig:
    """A config whose __setattr__ ignores the value without raising."""

    def __setattr__(self, name: str, value: Any) -> None:
        pass


def test_set_hf_config_attr_falls_back_on_a_strict_config() -> None:
    from nemo_rl.models.megatron.nm4_video_temporal_compression import (
        _set_hf_config_attr,
    )

    plain = SimpleNamespace()
    assert _set_hf_config_attr(plain, "video_temporal_patch_size", 2) is False
    assert plain.video_temporal_patch_size == 2

    strict = _StrictConfig()
    assert _set_hf_config_attr(strict, "video_temporal_patch_size", 2) is True
    assert strict.video_temporal_patch_size == 2
    assert _set_hf_config_attr(strict, "separate_video_embedder", True) is True
    assert strict.separate_video_embedder is True

    with pytest.raises(RuntimeError, match="reads back None"):
        _set_hf_config_attr(_DroppingConfig(), "video_temporal_patch_size", 2)


def test_apply_block_to_hf_config_returns_the_source_t() -> None:
    from nemo_rl.models.megatron.nm4_video_temporal_compression import (
        apply_video_temporal_compression_to_hf_config as _apply_video_temporal_compression_to_hf_config,
    )

    video_tc = VideoTemporalCompressionConfig(temporal_patch_size=2)

    untouched = _StrictConfig()
    assert _apply_video_temporal_compression_to_hf_config(untouched, None) == 1
    assert not hasattr(untouched, "video_temporal_patch_size")

    config = _StrictConfig()
    assert _apply_video_temporal_compression_to_hf_config(config, video_tc) == 1
    assert config.video_temporal_patch_size == 2
    # Bridge owns separate_video_embedder (default True, checked for T>1).
    assert not hasattr(config, "separate_video_embedder")

    # The HF weight import of a T=1 source needs the lazy init; the provider
    # build, refit and export load no HF weights and do not.
    with pytest.raises(ValueError, match="init_missing_video_embedder=true"):
        _apply_video_temporal_compression_to_hf_config(
            _StrictConfig(), video_tc, imports_weights=True
        )
    assert (
        _apply_video_temporal_compression_to_hf_config(
            _StrictConfig(),
            VideoTemporalCompressionConfig(
                temporal_patch_size=2, init_missing_video_embedder=True
            ),
            imports_weights=True,
        )
        == 1
    )

    exported = SimpleNamespace(video_temporal_patch_size=2)
    assert _apply_video_temporal_compression_to_hf_config(exported, video_tc) == 2

    with pytest.raises(ValueError, match="use the checkpoint's T"):
        _apply_video_temporal_compression_to_hf_config(
            SimpleNamespace(video_temporal_patch_size=2),
            VideoTemporalCompressionConfig(temporal_patch_size=1),
        )


# ---------------------------------------------------------------------------
# setup_model_config
# ---------------------------------------------------------------------------


@dataclass
class _Provider:
    hidden_size: int = 8
    video_temporal_patch_size: int = 1
    separate_video_embedder: bool = True
    temporal_ckpt_compat: bool = False


@dataclass
class _OldProvider:
    hidden_size: int = 8


class _ReachedProvider(Exception):
    def __init__(self, model_cfg: Any) -> None:
        super().__init__()
        self.model_cfg = model_cfg


def _stop_at_provider(model_cfg: Any, config: Any) -> None:
    raise _ReachedProvider(model_cfg)


def _policy(
    *,
    video_tc: dict[str, Any] | None = None,
    model_overrides: dict[str, Any] | None = None,
    pretrained: dict[str, Any] | None = None,
) -> dict[str, Any]:
    policy: dict[str, Any] = {
        "model_name": "/hf/model",
        "megatron_cfg": {"mimo": {"parallelism": {}}},
    }
    if video_tc is not None:
        policy["megatron_cfg"]["mimo"]["video_temporal_compression"] = video_tc
    if model_overrides is not None:
        policy["megatron_cfg"]["model_overrides"] = model_overrides
    if pretrained is not None:
        policy["pretrained_checkpoint"] = pretrained
    return policy


def _provider_from_hf(
    policy: dict[str, Any], hf_cfg: Any, build_provider: Any
) -> tuple[Any, MagicMock]:
    """Run setup_model_config on the HF-direct MIMO path up to the parallelism step."""
    import torch

    from nemo_rl.models.megatron.setup import setup_model_config

    def from_hf_config(config: Any) -> Any:
        assert config is hf_cfg
        bridge = MagicMock()
        bridge.to_megatron_provider.side_effect = lambda load_weights: build_provider(
            config
        )
        return bridge

    with (
        patch("nemo_rl.models.megatron.setup.validate_router_replay_config"),
        patch("transformers.AutoConfig.from_pretrained", return_value=hf_cfg),
        patch("nemo_rl.models.megatron.setup.AutoBridge") as auto_bridge,
        patch(
            "nemo_rl.models.megatron.setup._apply_parallelism_config",
            side_effect=_stop_at_provider,
        ),
        pytest.raises(_ReachedProvider) as reached,
    ):
        auto_bridge.from_hf_config.side_effect = from_hf_config
        setup_model_config(policy, 0, torch.bfloat16, "/hf/model", "/hf/model")
    return reached.value.model_cfg, auto_bridge


def _bridge_reads_t(config: Any) -> _Provider:
    """What the NM4 Bridge does: provider T from the top level of the HF config."""
    return _Provider(
        video_temporal_patch_size=getattr(config, "video_temporal_patch_size", 1)
    )


@pytest.mark.mcore
def test_hf_path_without_block_is_unchanged() -> None:
    hf_cfg = _StrictConfig()
    provider = _Provider()
    model_cfg, _ = _provider_from_hf(_policy(), hf_cfg, lambda config: provider)

    assert model_cfg is provider
    assert model_cfg == _Provider()
    assert not hasattr(hf_cfg, "video_temporal_patch_size")


@pytest.mark.mcore
def test_hf_path_sets_t_before_the_provider_and_the_flag_on_it() -> None:
    hf_cfg = _StrictConfig()
    policy = _policy(
        video_tc={"temporal_patch_size": 2, "init_missing_video_embedder": True},
        model_overrides={"hidden_size": 16},
    )
    model_cfg, _ = _provider_from_hf(policy, hf_cfg, _bridge_reads_t)

    assert hf_cfg.video_temporal_patch_size == 2
    assert model_cfg == _Provider(
        hidden_size=16, video_temporal_patch_size=2, temporal_ckpt_compat=True
    )
    # The user config is not mutated.
    assert policy["megatron_cfg"]["model_overrides"] == {"hidden_size": 16}


@pytest.mark.mcore
def test_hf_path_rejects_a_provider_that_ignores_t() -> None:
    policy = _policy(video_tc={"temporal_patch_size": 2})
    with pytest.raises(ValueError, match="did not take T from the HF config"):
        _provider_from_hf(policy, _StrictConfig(), lambda config: _Provider())


@pytest.mark.mcore
def test_hf_path_rejects_a_provider_without_the_fields() -> None:
    policy = _policy(video_tc={"temporal_patch_size": 2})
    with pytest.raises(ValueError, match="has no field"):
        _provider_from_hf(policy, _StrictConfig(), lambda config: _OldProvider())


def _provider_from_run_config(policy: dict[str, Any], provider: Any) -> Any:
    """Run setup_model_config on the megatron_bridge pretrained_checkpoint path."""
    import torch

    from nemo_rl.models.megatron.setup import setup_model_config

    with (
        patch("nemo_rl.models.megatron.setup.validate_router_replay_config"),
        patch("nemo_rl.models.megatron.setup.os.path.exists", return_value=True),
        patch("nemo_rl.models.megatron.setup._patch_hf_config_double_instantiation"),
        patch(
            "nemo_rl.models.megatron.setup.load_model_config",
            return_value=(provider, None),
        ),
        patch(
            "nemo_rl.models.megatron.setup._unwrap_mimo_provider",
            side_effect=lambda model_cfg, config: model_cfg,
        ),
        patch(
            "nemo_rl.models.megatron.setup._apply_parallelism_config",
            side_effect=_stop_at_provider,
        ),
        pytest.raises(_ReachedProvider) as reached,
    ):
        setup_model_config(policy, 0, torch.bfloat16, "/hf/model", "/ckpt/iter_1")
    return reached.value.model_cfg


_PRETRAINED = {"format": "megatron_bridge", "path": "/ckpt/iter_1"}


@pytest.mark.mcore
def test_pretrained_checkpoint_maps_the_block_to_model_overrides() -> None:
    policy = _policy(
        video_tc={"temporal_patch_size": 2, "init_missing_video_embedder": True},
        pretrained=_PRETRAINED,
    )
    # A T=1 source provider; Bridge keeps its own separate_video_embedder.
    model_cfg = _provider_from_run_config(policy, _Provider())
    assert model_cfg == _Provider(
        video_temporal_patch_size=2, temporal_ckpt_compat=True
    )


@pytest.mark.mcore
def test_pretrained_checkpoint_keeps_a_trained_t() -> None:
    """The block sets T; the source T is checked once, before the model build."""
    trained = _Provider(video_temporal_patch_size=2)
    policy = _policy(video_tc={"temporal_patch_size": 2}, pretrained=_PRETRAINED)
    assert _provider_from_run_config(policy, trained) == trained


@pytest.mark.mcore
def test_pretrained_checkpoint_without_block_keeps_its_t() -> None:
    provider = _Provider(video_temporal_patch_size=2)
    model_cfg = _provider_from_run_config(_policy(pretrained=_PRETRAINED), provider)
    assert model_cfg is provider


@pytest.mark.mcore
@pytest.mark.parametrize(
    "overrides",
    [
        {"temporal_ckpt_compat": False},
        {"video_temporal_patch_size": 2},
    ],
)
@pytest.mark.parametrize("with_block", [True, False])
def test_model_overrides_cannot_set_the_video_fields(
    overrides: dict[str, Any], with_block: bool
) -> None:
    """model_overrides miss the HF import bridge, so the block is the only way in."""
    video_tc = {"temporal_patch_size": 2} if with_block else None
    on_run_config = _policy(
        video_tc=video_tc, model_overrides=overrides, pretrained=_PRETRAINED
    )
    with pytest.raises(ValueError, match="model_overrides sets"):
        _provider_from_run_config(on_run_config, _Provider())
    on_hf = _policy(video_tc=video_tc, model_overrides=overrides)
    with pytest.raises(ValueError, match="model_overrides sets"):
        _provider_from_hf(on_hf, _StrictConfig(), _bridge_reads_t)


# ---------------------------------------------------------------------------
# HF weight import (initialize_hf)
# ---------------------------------------------------------------------------


def _run_initialize_hf(policy: dict[str, Any], bridge: Any) -> None:
    from nemo_rl.models.megatron.setup import setup_mimo_model_and_optimizer

    megatron_cfg = MagicMock()
    megatron_cfg.checkpoint.load = None

    def setup_megatron_mimo(
        state: Any, build_data_iterators_fn: Any = None, **kwargs: Any
    ) -> SimpleNamespace:
        kwargs["model_init_fn"]("model", "infra")
        return SimpleNamespace(
            schedulers={},
            active_module_name="language",
            global_state=state,
            model=[],
            optimizer=None,
        )

    with (
        patch("nemo_rl.models.megatron.setup.GlobalState"),
        patch(
            "nemo_rl.models.megatron.setup._patch_bridge_signal_handler_for_worker_threads"
        ),
        patch(
            "nemo_rl.models.megatron.setup._register_mistral_pretokenized_config_safe_global"
        ),
        patch(
            "megatron.bridge.training.setup_megatron_mimo.setup_megatron_mimo",
            new=setup_megatron_mimo,
        ),
        patch(
            "megatron.bridge.models.megatron_mimo.MegatronMIMOBridge.from_hf_pretrained",
            return_value=bridge,
        ),
    ):
        setup_mimo_model_and_optimizer(
            policy, megatron_cfg, load_optimizer=True, load_weights=True
        )


@pytest.mark.mcore
def test_initialize_hf_prepares_the_import_bridge_before_loading() -> None:
    from megatron.bridge.models.nemotron4.nemotron4_bridge import Nemotron4Bridge

    hf_config = _StrictConfig()
    model_bridge = Nemotron4Bridge()
    bridge = MagicMock()
    bridge.hf_pretrained.config = hf_config
    bridge.source_bridge = model_bridge
    seen = {}

    def load_hf_weights(model: Any, infra: Any) -> None:
        seen["t"] = hf_config.video_temporal_patch_size
        seen["compat"] = model_bridge.temporal_ckpt_compat
        seen["source_t"] = model_bridge.source_video_temporal_patch_size

    bridge.load_hf_weights.side_effect = load_hf_weights
    _run_initialize_hf(
        _policy(
            video_tc={"temporal_patch_size": 2, "init_missing_video_embedder": True}
        ),
        bridge,
    )
    assert seen == {"t": 2, "compat": True, "source_t": 1}


@pytest.mark.mcore
def test_initialize_hf_without_block_leaves_the_bridge_alone() -> None:
    from megatron.bridge.models.nemotron4.nemotron4_bridge import Nemotron4Bridge

    hf_config = _StrictConfig()
    model_bridge = Nemotron4Bridge()
    bridge = MagicMock()
    bridge.hf_pretrained.config = hf_config
    bridge.source_bridge = model_bridge
    _run_initialize_hf(_policy(), bridge)

    bridge.load_hf_weights.assert_called_once_with("model", infra="infra")
    assert not hasattr(hf_config, "video_temporal_patch_size")
    assert vars(model_bridge) == {}
    assert model_bridge.temporal_ckpt_compat is False
    assert model_bridge.source_video_temporal_patch_size is None


@pytest.mark.mcore
def test_mimo_route_bridges_see_the_block() -> None:
    """Route registries are built from the per-model bridge after nemo_rl sets T.

    Uses Bridge's own MIMO bridge and route helpers with a stand-in per-model
    bridge, so it checks the order and the copy semantics that the import relies on.
    """
    from megatron.bridge.models.conversion.mapping_registry import (
        MegatronMappingRegistry,
    )
    from megatron.bridge.models.megatron_mimo import MegatronMIMOBridge
    from megatron.bridge.models.megatron_mimo.conversion.orchestrator import (
        bind_hf_source_to_bridge,
        make_route_local_bridge,
    )
    from megatron.bridge.models.nemotron4.nemotron4_bridge import Nemotron4Bridge

    from nemo_rl.models.megatron.nm4_video_temporal_compression import (
        apply_video_temporal_compression_to_import_bridge,
    )

    class _SourceBridge(Nemotron4Bridge):
        def mapping_registry(self) -> MegatronMappingRegistry:
            self.registry_t = self.hf_config.video_temporal_patch_size
            return MegatronMappingRegistry()

    source = _SourceBridge()
    hf_pretrained = SimpleNamespace(config=_StrictConfig())
    bridge = MegatronMIMOBridge.__new__(MegatronMIMOBridge)
    bridge.hf_pretrained = hf_pretrained
    bridge.export_weight_dtype = "bf16"
    bridge._source_bridge_override = source

    apply_video_temporal_compression_to_import_bridge(
        bridge,
        VideoTemporalCompressionConfig(
            temporal_patch_size=2, init_missing_video_embedder=True
        ),
    )
    # What MegatronMIMOBridge.load_hf_weights -> import_hf_to_megatron_mimo does.
    bind_hf_source_to_bridge(bridge.source_bridge, hf_pretrained)
    route = SimpleNamespace(source_prefix="")
    wrapped = make_route_local_bridge(bridge.source_bridge, route)

    assert source.registry_t == 2
    assert wrapped.temporal_ckpt_compat is True
    assert wrapped.source_video_temporal_patch_size == 1


# ---------------------------------------------------------------------------
# Megatron checkpoint loads: resume keeps T; pretrained_checkpoint may add the
# video embedder (phase 2)
# ---------------------------------------------------------------------------


def _write_run_config(iter_dir: Path, ckpt_t: int | None, *, mimo: bool) -> None:
    iter_dir.mkdir(parents=True)
    model: dict[str, Any] = {"hidden_size": 8}
    if ckpt_t is not None:
        model["video_temporal_patch_size"] = ckpt_t
    if mimo:
        model = {"standard_provider": model, "encoder_params": {}}
    (iter_dir / "run_config.yaml").write_text(yaml.safe_dump({"model": model}))


@pytest.mark.parametrize("mimo", [True, False], ids=["mimo", "standard"])
@pytest.mark.parametrize("ckpt_t", [None, 1, 2])
@pytest.mark.parametrize("layout", ["iter_dir", "tracker", "release", "scan"])
def test_run_config_reader_finds_t(
    tmp_path: Path, layout: str, ckpt_t: int | None, mimo: bool
) -> None:
    from nemo_rl.models.megatron.nm4_video_temporal_compression import (
        run_config_video_temporal_patch_size,
    )

    root = tmp_path / "weights"
    iter_name = "release" if layout == "release" else "iter_0000020"
    _write_run_config(root / iter_name, ckpt_t, mimo=mimo)
    (root / "iter_0000010").mkdir()
    if layout in ("tracker", "release"):
        tracker = "release" if layout == "release" else "20"
        (root / "latest_checkpointed_iteration.txt").write_text(tracker + "\n")
    path = root / iter_name if layout == "iter_dir" else root
    assert run_config_video_temporal_patch_size(str(path)) == (ckpt_t or 1)


def test_run_config_reader_fails_loudly(tmp_path: Path) -> None:
    from nemo_rl.models.megatron.nm4_video_temporal_compression import (
        run_config_video_temporal_patch_size,
    )

    # No checkpoint at all.
    with pytest.raises(FileNotFoundError, match="has no run_config.yaml"):
        run_config_video_temporal_patch_size(str(tmp_path))
    # The tracker points at an iteration directory that is missing.
    _write_run_config(tmp_path / "iter_0000010", 2, mimo=True)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("20\n")
    with pytest.raises(FileNotFoundError, match="iter_0000020"):
        run_config_video_temporal_patch_size(str(tmp_path))
    # A bad tracker raises; it does not fall back to the iter_* scan.
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("latest\n")
    with pytest.raises(ValueError, match="unexpected value 'latest'"):
        run_config_video_temporal_patch_size(str(tmp_path))


def test_run_config_reader_reads_msc_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An msc:// checkpoint (here the MSC POSIX provider) gives its T, not a skip."""
    import json
    import uuid

    from nemo_rl.models.megatron.nm4_video_temporal_compression import (
        run_config_video_temporal_patch_size,
    )

    profile = "test-" + uuid.uuid4().hex
    config = tmp_path / "msc.json"
    objects = tmp_path / "objects"
    config.write_text(
        json.dumps(
            {
                "profiles": {
                    profile: {
                        "storage_provider": {
                            "type": "file",
                            "options": {"base_path": str(objects)},
                        }
                    }
                }
            }
        )
    )
    monkeypatch.setenv("MSC_CONFIG", str(config))
    weights = objects / "run" / "weights"
    _write_run_config(weights / "iter_0000020", 2, mimo=True)
    (weights / "latest_checkpointed_iteration.txt").write_text("20\n")

    url = f"msc://{profile}/run/weights"
    assert run_config_video_temporal_patch_size(url) == 2
    assert run_config_video_temporal_patch_size(url + "/iter_0000020") == 2
    with pytest.raises(FileNotFoundError):
        run_config_video_temporal_patch_size(f"msc://{profile}/run/missing")


@pytest.mark.parametrize(
    "source_t,model_t,resume,init_missing,error",
    [
        # Same T always loads.
        (1, 1, False, False, None),
        (2, 2, False, False, None),
        (1, 1, True, False, None),
        (2, 2, True, True, None),
        # A resume never changes T, flag or not.
        (1, 2, True, True, "A resume cannot change T"),
        (2, 1, True, True, "A resume cannot change T"),
        (2, 1, True, False, "A resume cannot change T"),
        # A trained T>1 embedder fits only its own T.
        (2, 1, False, True, "use the checkpoint's T"),
        (2, 1, False, False, "use the checkpoint's T"),
        # T=1 into T>1 needs the lazy init.
        (1, 2, False, False, "init_missing_video_embedder=true"),
        (1, 2, False, True, None),
    ],
)
def test_video_t_transition_rules(
    source_t: int, model_t: int, resume: bool, init_missing: bool, error: str | None
) -> None:
    from nemo_rl.models.megatron.nm4_video_temporal_compression import (
        video_t_transition_error,
    )

    result = video_t_transition_error(
        source_t, model_t, resume=resume, init_missing=init_missing
    )
    if error is None:
        assert result is None
    else:
        assert result is not None and error in result


def _weights_dir(tmp_path: Path, ckpt_t: int | None) -> Path:
    """A nemo_rl policy/weights directory: tracker plus iter_0000000/run_config.yaml."""
    weights = tmp_path / "weights"
    iteration = weights / "iter_0000000"
    iteration.mkdir(parents=True)
    (weights / "latest_checkpointed_iteration.txt").write_text("0\n")
    lines = ["model:", "  standard_provider:", "    hidden_size: 8"]
    if ckpt_t is not None:
        lines.append(f"    video_temporal_patch_size: {ckpt_t}")
        lines.append("  encoder_params:")
        lines.append(f"      video_temporal_patch_size: {ckpt_t}")
    (iteration / "run_config.yaml").write_text("\n".join(lines) + "\n")
    return weights


def _megatron_cfg(
    model_t: int, load: Any = None, pretrained: Any = None, compat: bool = False
) -> Any:
    return SimpleNamespace(
        model=SimpleNamespace(
            standard_provider=_Provider(
                video_temporal_patch_size=model_t, temporal_ckpt_compat=compat
            )
        ),
        checkpoint=SimpleNamespace(load=load, pretrained_checkpoint=pretrained),
    )


def _check(policy: dict[str, Any], megatron_cfg: Any, **kwargs: Any) -> None:
    from nemo_rl.models.megatron.nm4_video_temporal_compression import (
        check_mimo_checkpoint_video_temporal_patch_size,
    )

    check_mimo_checkpoint_video_temporal_patch_size(policy, megatron_cfg, **kwargs)


@pytest.mark.parametrize("ckpt_t,model_t", [(None, 2), (1, 2), (2, 1)])
@pytest.mark.parametrize("layout", ["root", "iter_dir"])
def test_resume_cannot_change_t(
    tmp_path: Path, ckpt_t: int | None, model_t: int, layout: str
) -> None:
    weights = _weights_dir(tmp_path, ckpt_t)
    load = weights if layout == "root" else weights / "iter_0000000"
    with pytest.raises(ValueError, match="A resume cannot change T"):
        _check(
            _policy(),
            _megatron_cfg(model_t, load=str(load)),
            direct_hf=True,
            resume_exists=True,
        )


@pytest.mark.parametrize("ckpt_t,model_t", [(None, 1), (1, 1), (2, 2)])
def test_resume_with_the_same_t_passes(
    tmp_path: Path, ckpt_t: int | None, model_t: int
) -> None:
    load = str(_weights_dir(tmp_path, ckpt_t))
    _check(
        _policy(), _megatron_cfg(model_t, load=load), direct_hf=True, resume_exists=True
    )


@pytest.mark.parametrize("ckpt_t", [None, 1])
@pytest.mark.parametrize("layout", ["root", "iter_dir"])
def test_t1_megatron_pretrained_checkpoint_into_t2_derives_the_video_embedder(
    tmp_path: Path, ckpt_t: int | None, layout: str, capsys: pytest.CaptureFixture
) -> None:
    """Phase 2: a T=1 megatron_bridge checkpoint starts a T=2 run on the finetune path."""
    weights = _weights_dir(tmp_path, ckpt_t)
    pretrained = str(weights if layout == "root" else weights / "iter_0000000")
    policy = _policy(
        video_tc={"temporal_patch_size": 2, "init_missing_video_embedder": True},
        pretrained={"format": "megatron_bridge", "path": pretrained},
    )
    _check(
        policy,
        _megatron_cfg(2, pretrained=pretrained, compat=True),
        direct_hf=False,
        resume_exists=False,
    )
    out = capsys.readouterr().out
    assert "saved with T=1 and this run builds T=2" in out
    assert "cat([W_image / 2] * 2, dim=1)" in out
    for reset in ("step count", "LR schedule", "optimizer", "data state"):
        assert reset in out


def test_t1_to_t2_notes_print_on_rank_0_only(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """The check runs on every worker; only global rank 0 prints the notes."""
    pretrained = str(_weights_dir(tmp_path, 1))
    policy = _policy(
        video_tc={"temporal_patch_size": 2, "init_missing_video_embedder": True},
        pretrained={"format": "megatron_bridge", "path": pretrained},
    )
    import torch.distributed as dist

    with (
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "get_rank", return_value=5),
    ):
        _check(
            policy,
            _megatron_cfg(2, pretrained=pretrained, compat=True),
            direct_hf=False,
            resume_exists=False,
        )
        assert capsys.readouterr().out == ""
        # The raises still fire on every rank.
        with pytest.raises(ValueError, match="init_missing_video_embedder=true"):
            _check(
                policy,
                _megatron_cfg(2, pretrained=pretrained, compat=False),
                direct_hf=False,
                resume_exists=False,
            )
    with (
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "get_rank", return_value=0),
    ):
        _check(
            policy,
            _megatron_cfg(2, pretrained=pretrained, compat=True),
            direct_hf=False,
            resume_exists=False,
        )
    assert "saved with T=1 and this run builds T=2" in capsys.readouterr().out


def test_random_init_pretrained_checkpoint_is_not_checked(
    capsys: pytest.CaptureFixture,
) -> None:
    """load_weights=false: setup clears checkpoint.pretrained_checkpoint; no warning."""
    policy = _policy(
        video_tc={"temporal_patch_size": 2, "init_missing_video_embedder": True},
        pretrained={"format": "megatron_bridge", "path": "/x", "load_weights": False},
    )
    _check(
        policy,
        _megatron_cfg(2, pretrained=None, compat=True),
        direct_hf=False,
        resume_exists=False,
    )
    assert capsys.readouterr().out == ""


@pytest.mark.mcore
def test_pretrained_routing_gives_the_provider_t2_and_the_flag_and_passes_the_check(
    tmp_path: Path,
) -> None:
    """setup_model_config output feeds the setup check: T=1 source plus the block."""
    pretrained = str(_weights_dir(tmp_path, 1) / "iter_0000000")
    policy = _policy(
        video_tc={"temporal_patch_size": 2, "init_missing_video_embedder": True},
        pretrained={"format": "megatron_bridge", "path": pretrained},
    )
    model_cfg = _provider_from_run_config(policy, _Provider())
    assert model_cfg.video_temporal_patch_size == 2
    assert model_cfg.separate_video_embedder is True
    assert model_cfg.temporal_ckpt_compat is True
    megatron_cfg = SimpleNamespace(
        model=SimpleNamespace(standard_provider=model_cfg),
        checkpoint=SimpleNamespace(load=None, pretrained_checkpoint=pretrained),
    )
    _check(policy, megatron_cfg, direct_hf=False, resume_exists=False)

    # The same routing without the flag stops at setup.
    policy["megatron_cfg"]["mimo"]["video_temporal_compression"][
        "init_missing_video_embedder"
    ] = False
    megatron_cfg.model.standard_provider = _provider_from_run_config(
        policy, _Provider()
    )
    with pytest.raises(ValueError, match="init_missing_video_embedder=true"):
        _check(policy, megatron_cfg, direct_hf=False, resume_exists=False)


def test_t1_megatron_pretrained_checkpoint_into_t2_needs_the_flag(
    tmp_path: Path,
) -> None:
    pretrained = str(_weights_dir(tmp_path, 1))
    policy = _policy(
        video_tc={"temporal_patch_size": 2, "init_missing_video_embedder": False},
        pretrained={"format": "megatron_bridge", "path": pretrained},
    )
    with pytest.raises(ValueError, match="init_missing_video_embedder=true"):
        _check(
            policy,
            _megatron_cfg(2, pretrained=pretrained, compat=False),
            direct_hf=False,
            resume_exists=False,
        )


@pytest.mark.parametrize("compat", [True, False])
def test_t2_megatron_pretrained_checkpoint_keeps_its_t(
    tmp_path: Path, compat: bool
) -> None:
    """A source T>1 with another model T raises, flag or not; the same T passes."""
    pretrained = str(_weights_dir(tmp_path, 2))
    policy = _policy(pretrained={"format": "megatron_bridge", "path": pretrained})
    with pytest.raises(ValueError, match="use the checkpoint's T"):
        _check(
            policy,
            _megatron_cfg(1, pretrained=pretrained, compat=compat),
            direct_hf=False,
            resume_exists=False,
        )
    _check(
        policy,
        _megatron_cfg(2, pretrained=pretrained, compat=compat),
        direct_hf=False,
        resume_exists=False,
    )


@pytest.mark.parametrize("ckpt_t,model_t", [(1, 2), (2, 1)])
def test_resume_cannot_change_t_even_with_the_flag_and_a_pretrained_checkpoint(
    tmp_path: Path, ckpt_t: int, model_t: int
) -> None:
    """A resume (checkpoint.load exists) wins over pretrained_checkpoint and keeps T."""
    resume = str(_weights_dir(tmp_path / "resume", ckpt_t))
    pretrained = str(_weights_dir(tmp_path / "pretrained", model_t))
    policy = _policy(
        video_tc={"temporal_patch_size": model_t, "init_missing_video_embedder": True},
        pretrained={"format": "megatron_bridge", "path": pretrained},
    )
    with pytest.raises(ValueError, match="A resume cannot change T"):
        _check(
            policy,
            _megatron_cfg(model_t, load=resume, pretrained=pretrained, compat=True),
            direct_hf=False,
            resume_exists=True,
        )


def test_megatron_lm_pretrained_checkpoint_supports_only_t1() -> None:
    policy = _policy(pretrained={"format": "megatron_lm", "path": "/mlm"})
    with pytest.raises(NotImplementedError, match="Megatron-LM pretrained_checkpoint"):
        _check(
            policy,
            _megatron_cfg(2, pretrained="/mlm"),
            direct_hf=False,
            resume_exists=False,
        )
    _check(
        policy,
        _megatron_cfg(1, pretrained="/mlm"),
        direct_hf=False,
        resume_exists=False,
    )


def test_hf_start_is_not_checked_and_an_unreadable_checkpoint_fails(
    tmp_path: Path,
) -> None:
    # HF start: nothing Megatron is loaded; the provider attribute is not even read.
    _check(_policy(), SimpleNamespace(), direct_hf=True, resume_exists=False)
    # A T>1 model with a resume checkpoint without run_config.yaml raises
    # instead of skipping the T check.
    with pytest.raises(FileNotFoundError, match="has no run_config.yaml"):
        _check(
            _policy(),
            _megatron_cfg(2, load=str(tmp_path)),
            direct_hf=True,
            resume_exists=True,
        )
    # A T=1 model builds no video module; Bridge's load reports the checkpoint.
    _check(
        _policy(),
        _megatron_cfg(1, load=str(tmp_path)),
        direct_hf=True,
        resume_exists=True,
    )


@pytest.mark.mcore
def test_setup_checks_the_resume_checkpoint_before_building(tmp_path: Path) -> None:
    from nemo_rl.models.megatron.setup import setup_mimo_model_and_optimizer

    megatron_cfg = MagicMock()
    megatron_cfg.checkpoint.load = str(_weights_dir(tmp_path, None))
    megatron_cfg.model.standard_provider = _Provider(video_temporal_patch_size=2)
    with (
        patch("nemo_rl.models.megatron.setup.GlobalState"),
        patch(
            "nemo_rl.models.megatron.setup._patch_bridge_signal_handler_for_worker_threads"
        ),
        patch(
            "nemo_rl.models.megatron.setup._register_mistral_pretokenized_config_safe_global"
        ),
        patch("nemo_rl.models.megatron.setup.checkpoint_exists", return_value=True),
        patch(
            "megatron.bridge.training.setup_megatron_mimo.setup_megatron_mimo"
        ) as build,
        pytest.raises(ValueError, match="A resume cannot change T"),
    ):
        setup_mimo_model_and_optimizer(
            _policy(video_tc={"temporal_patch_size": 2}),
            megatron_cfg,
            load_optimizer=True,
            load_weights=True,
        )
    build.assert_not_called()


@pytest.mark.mcore
def test_setup_builds_a_t2_model_from_a_t1_pretrained_checkpoint(
    tmp_path: Path,
) -> None:
    from nemo_rl.models.megatron.setup import setup_mimo_model_and_optimizer

    pretrained = str(_weights_dir(tmp_path, 1) / "iter_0000000")
    megatron_cfg = MagicMock()
    megatron_cfg.checkpoint.load = str(tmp_path / "new_run" / "weights")
    megatron_cfg.checkpoint.pretrained_checkpoint = pretrained
    megatron_cfg.model.standard_provider = _Provider(
        video_temporal_patch_size=2, temporal_ckpt_compat=True
    )
    policy = _policy(
        video_tc={"temporal_patch_size": 2, "init_missing_video_embedder": True},
        pretrained={"format": "megatron_bridge", "path": pretrained},
    )
    with (
        patch("nemo_rl.models.megatron.setup.GlobalState"),
        patch(
            "nemo_rl.models.megatron.setup._patch_bridge_signal_handler_for_worker_threads"
        ),
        patch(
            "nemo_rl.models.megatron.setup._register_mistral_pretokenized_config_safe_global"
        ),
        patch("nemo_rl.models.megatron.setup.checkpoint_exists", return_value=False),
        patch(
            "megatron.bridge.training.setup_megatron_mimo.setup_megatron_mimo"
        ) as build,
    ):
        setup_mimo_model_and_optimizer(
            policy, megatron_cfg, load_optimizer=True, load_weights=True
        )
    build.assert_called_once()
    # No HF import on the pretrained_checkpoint path: Bridge loads the checkpoint.
    assert "model_init_fn" not in build.call_args.kwargs


# ---------------------------------------------------------------------------
# Refit and HF export bridge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_t", [1, 2])
def test_refit_and_export_bridge_gets_the_model_t(model_t: int) -> None:
    """The model T comes from the built provider, with or without the block."""
    from nemo_rl.models.megatron.nm4_video_temporal_compression import (
        apply_video_temporal_compression_to_refit_bridge,
    )

    hf_config = _StrictConfig()
    bridge = SimpleNamespace(hf_pretrained=SimpleNamespace(config=hf_config))
    apply_video_temporal_compression_to_refit_bridge(bridge, model_t)
    if model_t > 1:
        assert hf_config.video_temporal_patch_size == model_t
    else:
        assert not hasattr(hf_config, "video_temporal_patch_size")


def test_refit_bridge_t_from_a_t2_checkpoint_without_the_block(tmp_path: Path) -> None:
    """A T=2 megatron_bridge pretrained_checkpoint without the block.

    The provider takes T=2 from run_config.yaml while the refit and export bridge
    reads the T=1 HF config of policy.model_name; the bridge must still get T=2.
    """
    from nemo_rl.models.megatron.nm4_video_temporal_compression import (
        apply_video_temporal_compression_to_refit_bridge,
        resolve_video_temporal_compression,
        run_config_video_temporal_patch_size,
    )

    weights = _weights_dir(tmp_path, 2)
    policy = _policy(pretrained={"format": "megatron_bridge", "path": str(weights)})
    assert resolve_video_temporal_compression(policy) is None
    hf_config = SimpleNamespace(video_temporal_patch_size=None)
    bridge = SimpleNamespace(hf_pretrained=SimpleNamespace(config=hf_config))
    apply_video_temporal_compression_to_refit_bridge(
        bridge, run_config_video_temporal_patch_size(str(weights))
    )
    assert hf_config.video_temporal_patch_size == 2


# ---------------------------------------------------------------------------
# Facts the driver copies from Bridge (it cannot import Bridge)
# ---------------------------------------------------------------------------


@pytest.mark.mcore
def test_provider_fields_match_the_overrides_and_the_bridge_provider() -> None:
    from megatron.bridge.models.nemotron4.nemotron4_provider import (
        Nemotron4VLModelProvider,
    )

    from nemo_rl.models.megatron.nm4_video_temporal_compression import (
        VIDEO_TEMPORAL_COMPRESSION_PROVIDER_FIELDS,
        add_video_temporal_compression_overrides,
    )

    overrides = add_video_temporal_compression_overrides(
        _Provider(),
        None,
        VideoTemporalCompressionConfig(temporal_patch_size=2),
        set_patch_size=True,
    )
    assert set(overrides) == set(VIDEO_TEMPORAL_COMPRESSION_PROVIDER_FIELDS)
    provider_fields = {f.name for f in dataclasses.fields(Nemotron4VLModelProvider)}
    assert set(VIDEO_TEMPORAL_COMPRESSION_PROVIDER_FIELDS) <= provider_fields


@pytest.mark.mcore
def test_temporal_patch_size_bound_matches_bridge() -> None:
    from megatron.bridge.models.nemotron4.modeling_nemotron4_vl import (
        SUPPORTED_VIDEO_TEMPORAL_PATCH_SIZES,
    )

    for t in SUPPORTED_VIDEO_TEMPORAL_PATCH_SIZES:
        assert (
            VideoTemporalCompressionConfig(temporal_patch_size=t).temporal_patch_size
            == t
        )
    for t in (
        min(SUPPORTED_VIDEO_TEMPORAL_PATCH_SIZES) - 1,
        max(SUPPORTED_VIDEO_TEMPORAL_PATCH_SIZES) + 1,
    ):
        with pytest.raises(ValidationError):
            VideoTemporalCompressionConfig(temporal_patch_size=t)
