"""Executable capture fixtures for worker-image and earlier vLLM binders."""

import importlib.util
import logging
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_PATCHES_PATH = (
    Path(__file__).resolve().parents[4] / "nemo_rl/models/generation/vllm/patches.py"
)
_CAPTURER_PATH = "model_executor/layers/fused_moe/routed_experts_capturer.py"
_KERNEL_LOOKUP = """            moe_kernel = getattr(quant_method, "moe_kernel", None)
            impl = getattr(moe_kernel, "impl", None)
            fused_experts = getattr(impl, "fused_experts", None)
"""
# The binding body from the 78526129 image's VllmGenerationWorker environment.
# Imports and annotations are omitted so the callback contract runs without GPUs.
_WORKER_BINDER_SOURCE = """def bind_routed_experts_capturer(model, capturer):
    num_bound = 0
    for module in model.modules():
        if isinstance(module, RoutedExpertsCaptureSource):
            module.capture_fn = partial(capturer.capture, module.layer_id)
            num_bound += 1
            continue
        if not isinstance(module, MoERunner):
            continue
        capture_fn = partial(capturer.capture, module.layer_id)
        quant_method = module._quant_method
        if quant_method.is_monolithic:
            moe_kernel = getattr(quant_method, "moe_kernel", None)
            impl = getattr(moe_kernel, "impl", None)
            fused_experts = getattr(impl, "fused_experts", None)
            if not (
                isinstance(fused_experts, FusedMoEExpertsMonolithic)
                and fused_experts.supports_routing_replay_capture()
            ):
                raise ValueError(
                    "Routed-experts capture is not supported with monolithic "
                    f"MoE kernel {type(fused_experts).__name__}."
                )
            fused_experts.set_capture_fn(capture_fn)
            num_bound += 1
        elif isinstance(module.router, BaseRouter):
            module.router.set_capture_fn(capture_fn)
            num_bound += 1
        else:
            raise ValueError(
                "Routed-experts capture is not supported with router "
                f"{type(module.router).__name__}."
            )

    if num_bound == 0:
        raise ValueError("No supported MoE router found for routed-experts capture.")
"""

RouteIds = tuple[tuple[int, ...], ...]
CaptureFn = Callable[[RouteIds], None]
Binder = Callable[[object, object], None]
BinderFactory = Callable[[], Binder]


class _CaptureTarget:
    def __init__(self) -> None:
        self.capture_fn: CaptureFn | None = None

    def set_capture_fn(self, capture_fn: CaptureFn) -> None:
        self.capture_fn = capture_fn


class _Router(_CaptureTarget):
    pass


class _MonolithicExperts(_CaptureTarget):
    def __init__(self, supported: bool) -> None:
        super().__init__()
        self.supported = supported

    def supports_routing_replay_capture(self) -> bool:
        return self.supported


class _ModularExperts:
    pass


class _CaptureSource:
    pass


class _Runner:
    def __init__(
        self,
        *,
        layer_id: int,
        monolithic: bool,
        experts: _MonolithicExperts | _ModularExperts,
    ) -> None:
        self.layer_id = layer_id
        self.router = _Router()
        self._quant_method = SimpleNamespace(
            is_monolithic=monolithic,
            moe_kernel=SimpleNamespace(impl=SimpleNamespace(fused_experts=experts)),
            fused_experts=experts,
        )


class _Model:
    def __init__(self, *runners: _Runner) -> None:
        self.runners = runners

    def modules(self) -> Iterator[_Runner]:
        return iter(self.runners)


class _Capturer:
    def __init__(self) -> None:
        self.events: list[tuple[int, RouteIds]] = []

    def capture(self, layer_id: int, topk_ids: RouteIds) -> None:
        self.events.append((layer_id, topk_ids))


@pytest.fixture
def patches_module() -> ModuleType:
    # Serving containers also load this standalone module without NeMo-RL imports.
    spec = importlib.util.spec_from_file_location("r3_capture_patches", _PATCHES_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=["worker_nested_lookup", "lookup_before_branch", "pre_resolved"])
def binder_source(request: pytest.FixtureRequest) -> str:
    if request.param == "worker_nested_lookup":
        return _WORKER_BINDER_SOURCE
    without_lookup = _WORKER_BINDER_SOURCE.replace(_KERNEL_LOOKUP, "")
    if request.param == "lookup_before_branch":
        lookup = """        moe_kernel = getattr(quant_method, "moe_kernel", None)
        impl = getattr(moe_kernel, "impl", None)
        fused_experts = getattr(impl, "fused_experts", None)
"""
    else:
        # Earlier binders supplied a pre-resolved expert before this branch.
        lookup = "        fused_experts = quant_method.fused_experts\n"
    return without_lookup.replace(
        "        if quant_method.is_monolithic:\n",
        lookup + "        if quant_method.is_monolithic:\n",
    )


@pytest.fixture
def patch_binder(
    binder_source: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    patches_module: ModuleType,
) -> BinderFactory:
    source = tmp_path / "routed_experts_capturer.py"
    source.write_text(binder_source)

    def get_vllm_file(relative_path: str) -> str:
        assert relative_path == _CAPTURER_PATH
        return str(source)

    monkeypatch.setattr(patches_module, "_get_vllm_file", get_vllm_file)

    def load_patched_binder() -> Binder:
        patch_capture = (
            patches_module._patch_vllm_routed_experts_capture_router_fallback
        )
        assert patch_capture(logging.getLogger(__name__), required=True)
        patched_source = source.read_text()
        assert patch_capture(logging.getLogger(__name__), required=True)
        assert source.read_text() == patched_source
        scope = {
            "partial": partial,
            "RoutedExpertsCaptureSource": _CaptureSource,
            "MoERunner": _Runner,
            "FusedMoEExpertsMonolithic": _MonolithicExperts,
            "BaseRouter": _Router,
        }
        exec(compile(patched_source, str(source), "exec"), scope)
        return scope["bind_routed_experts_capturer"]

    return load_patched_binder


def test_supported_monolithic_capture_resolves_kernel_experts(
    patch_binder: BinderFactory,
) -> None:
    patched_binder = patch_binder()
    experts = _MonolithicExperts(supported=True)
    runner = _Runner(layer_id=7, monolithic=True, experts=experts)
    capturer = _Capturer()

    patched_binder(_Model(runner), capturer)

    assert experts.capture_fn is not None
    experts.capture_fn(((3, 8), (4, 9)))
    assert capturer.events == [(7, ((3, 8), (4, 9)))]
    assert runner.router.capture_fn is None


@pytest.mark.parametrize("monolithic", [False, True])
def test_router_capture_survives_replacing_experts(
    patch_binder: BinderFactory, monolithic: bool
) -> None:
    patched_binder = patch_binder()
    experts = _MonolithicExperts(False) if monolithic else _ModularExperts()
    runner = _Runner(layer_id=11, monolithic=monolithic, experts=experts)
    capturer = _Capturer()
    patched_binder(_Model(runner), capturer)

    assert runner.router.capture_fn is not None
    runner.router.capture_fn(((1, 5),))
    runner._quant_method.moe_kernel.impl.fused_experts = (
        _MonolithicExperts(False) if monolithic else _ModularExperts()
    )
    runner.router.capture_fn(((2, 6),))

    assert capturer.events == [(11, ((1, 5),)), (11, ((2, 6),))]


def test_multiple_native_modular_routers_keep_distinct_layer_ids(
    patch_binder: BinderFactory,
) -> None:
    patched_binder = patch_binder()
    first = _Runner(layer_id=2, monolithic=False, experts=_ModularExperts())
    second = _Runner(layer_id=19, monolithic=False, experts=_ModularExperts())
    capturer = _Capturer()
    patched_binder(_Model(first, second), capturer)

    assert first.router.capture_fn is not None
    assert second.router.capture_fn is not None
    first.router.capture_fn(((4, 7),))
    second.router.capture_fn(((3, 8),))

    assert capturer.events == [(2, ((4, 7),)), (19, ((3, 8),))]
