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
"""Megatron-LM's ``tools/persistent_cache`` for the Megatron trainer (opt-in).

Set ``NRL_MCORE_PERSISTENT_CACHE=1`` in the driver's environment before
``init_ray()``. Two things then happen:

* Every Megatron policy worker starts with Megatron-LM's ``_triton_patch_shim``
  first on ``PYTHONPATH`` (``worker_env_overrides``). Its ``sitecustomize`` makes
  the cache available on the node and patches the Triton, Inductor and HybridEP
  caches. The Inductor patch and the two CuTe patches each have a switch;
  ``WORKER_DEFAULTS`` turns the Inductor one on and keeps the CuTe ones off.
* The MIMO setup runs the weighted squared-ReLU prewarm before the model is
  allocated (``prewarm_weighted_squared_relu``), when
  ``MCORE_INDUCTOR_PREWARM_WEIGHTED_RELU=1``. The shim attaches the prewarm to
  Megatron-LM's own ``megatron.training.initialize._warmup_jit_function``, which the
  Megatron-Bridge setup never calls, so the call has to be made here.

Seeding, merging and baking the cache is done with Megatron-LM's scripts; see
docs/guides/persistent-jit-caches.md. For the ``megatron`` type this replaces
``compile_cache``: the shim takes over the Inductor, Triton and CUDA cache folders,
and the FlashInfer and flash-attention CuTe caches that ``compile_cache`` sets are
not kept for the trainer.
"""

import importlib.util
import logging
import os
from argparse import Namespace
from pathlib import Path
from typing import Any

ENABLE_VAR = "NRL_MCORE_PERSISTENT_CACHE"
SHIM_DIR_VAR = "NRL_MCORE_CACHE_SHIM_DIR"
PREWARM_VAR = "MCORE_INDUCTOR_PREWARM_WEIGHTED_RELU"
# Where the shim lives inside a Megatron-LM checkout.
SHIM_RELATIVE_PATH = "tools/persistent_cache/_triton_patch_shim"
# ``enable.sh`` defaults this switch to 1, and the shim records and replays
# Inductor's runtime autotune choices only when it is exactly "1". A driver value
# wins.
INDUCTOR_REPLAY_DEFAULT = {"MCORE_INDUCTOR_AUTOTUNE_RESTART_CACHE": "1"}
# The CuTe cache must stay off for NT4: kernels loaded from it break the
# sparse-attention kernels' preload, and its key fails on non-contiguous TVM-FFI
# tensors. The shim already treats an unset switch as off; these make it explicit
# and also override a value from the recipe's ``policy.megatron_cfg.env_vars``.
# A driver value wins, and ``enable.sh`` exports both as 1, so it must not be
# sourced on the driver.
CUTE_OFF_DEFAULTS = {
    "MCORE_CUTE_DSL_FILE_CACHE": "0",
    "MCORE_CUTE_DSL_AOT_CACHE": "0",
}
# Every variable ``worker_env_overrides`` gives a worker a default for.
WORKER_DEFAULTS = {**INDUCTOR_REPLAY_DEFAULT, **CUTE_OFF_DEFAULTS}

logger = logging.getLogger(__name__)


def enabled() -> bool:
    """Whether the Megatron-LM persistent cache is requested.

    Returns:
        True for ``1``, ``true``, ``yes`` or ``on``. False when the variable is
        unset, empty, ``0``, ``false``, ``no`` or ``off``. Case and surrounding
        whitespace are ignored.

    Raises:
        ValueError: ``NRL_MCORE_PERSISTENT_CACHE`` is neither an on nor an off value.
    """
    value = os.environ.get(ENABLE_VAR, "").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"", "0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid {ENABLE_VAR}={value!r}; expected 1 or 0")


def require_shim_on_pythonpath() -> None:
    """Check that this process has the shim directory on ``PYTHONPATH``.

    Called at worker start when the worker's own environment turns the cache on:
    the worker then skips ``compile_cache.seed``, and only a shim on ``PYTHONPATH``
    loads this cache.

    Raises:
        RuntimeError: ``shim_dir()`` is not an entry of ``PYTHONPATH``.
        ModuleNotFoundError: See ``shim_dir``.
        FileNotFoundError: See ``shim_dir``.
    """
    shim = shim_dir()
    if shim not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        raise RuntimeError(
            f"{ENABLE_VAR}=1 in this worker, but its shim {shim} is not on "
            f"PYTHONPATH: export {ENABLE_VAR} (and {SHIM_DIR_VAR}, if set) in the "
            "driver's environment before init_ray(), not in "
            "policy.megatron_cfg.env_vars"
        )


def shim_dir() -> str:
    """The directory holding Megatron-LM's ``sitecustomize`` shim.

    ``NRL_MCORE_CACHE_SHIM_DIR`` if set, else the one in the Megatron-LM checkout
    that provides ``megatron.core`` (found without importing it).

    Returns:
        The shim directory.

    Raises:
        ModuleNotFoundError: ``megatron.core`` is not importable and
            ``NRL_MCORE_CACHE_SHIM_DIR`` is not set.
        FileNotFoundError: The directory has no ``sitecustomize.py``.
    """
    override = os.environ.get(SHIM_DIR_VAR)
    if override:
        path = Path(override)
    else:
        spec = importlib.util.find_spec("megatron.core")
        if spec is None or spec.origin is None:
            raise ModuleNotFoundError(
                f"{ENABLE_VAR}=1 needs megatron.core, or {SHIM_DIR_VAR} set to the shim folder"
            )
        # <root>/megatron/core/__init__.py -> <root>
        path = Path(spec.origin).parents[2] / SHIM_RELATIVE_PATH
    if not (path / "sitecustomize.py").is_file():
        raise FileNotFoundError(
            f"Megatron-LM persistent cache shim not found in {path}; this Megatron-LM "
            f"has no tools/persistent_cache, or {SHIM_DIR_VAR} is wrong"
        )
    return str(path)


def worker_env_overrides() -> dict[str, str]:
    """Env vars that make a Megatron policy worker load the persistent cache.

    Reads the calling process's environment.

    Returns:
        ``{}`` when the cache is off. Otherwise every ``WORKER_DEFAULTS`` variable,
        set to the calling process's value if it has one and to the default if
        not, and ``PYTHONPATH`` with the shim directory in front of the existing
        value.

    Raises:
        ValueError: ``MCORE_CACHE_MODE`` is neither ``read`` nor ``write``, or it is
            ``write`` and ``MCORE_CACHE_DIR`` is not set. Also see ``enabled``.
        ModuleNotFoundError: See ``shim_dir``.
        FileNotFoundError: See ``shim_dir``.
    """
    if not enabled():
        return {}
    # enable.sh stops on these two; the shim alone only warns or does nothing.
    mode = os.environ.get("MCORE_CACHE_MODE", "read")
    if mode not in ("read", "write"):
        raise ValueError(
            f"MCORE_CACHE_MODE={mode!r} in the driver's environment: "
            "expected read or write"
        )
    if mode == "write" and not os.environ.get("MCORE_CACHE_DIR"):
        raise ValueError(
            "MCORE_CACHE_MODE=write needs MCORE_CACHE_DIR in the driver's environment"
        )
    env = {
        var: os.environ.get(var, default) for var, default in WORKER_DEFAULTS.items()
    }
    cute_on = [var for var in CUTE_OFF_DEFAULTS if env[var] == "1"]
    if cute_on:
        logger.warning(
            "%s=1 on the driver (Megatron-LM's enable.sh exports it): the CuTe cache "
            "is on for the Megatron workers. Export 0 to keep it off, as NT4 needs.",
            ", ".join(cute_on),
        )
    existing = os.environ.get("PYTHONPATH")
    env["PYTHONPATH"] = shim_dir() + (os.pathsep + existing if existing else "")
    return env


def _prewarm_args(standard_provider: Any, language_parallelism: Any) -> Namespace:
    """The fields ``inductor_prewarm`` reads, in Megatron-LM's argument names.

    ``rank`` is the exception: the helper takes it from the ``RANK`` variable.
    """
    # Deferred: megatron is an optional dependency; this module must import without it.
    from megatron.core.activations import squared_relu

    return Namespace(
        bf16=standard_provider.bf16,
        squared_relu=standard_provider.activation_func is squared_relu,
        use_fused_weighted_squared_relu=standard_provider.use_fused_weighted_squared_relu,
        # TransformerConfig calls it num_moe_experts, Megatron's arguments num_experts.
        num_experts=standard_provider.num_moe_experts,
        use_te_activation_func=standard_provider.use_te_activation_func,
        moe_apply_probs_on_input=standard_provider.moe_apply_probs_on_input,
        activation_func_tanh_clamp_scale=standard_provider.activation_func_tanh_clamp_scale,
        moe_ffn_hidden_size=standard_provider.moe_ffn_hidden_size,
        expert_tensor_parallel_size=language_parallelism.expert_tensor_parallel_size,
        mimo_llm_offset=language_parallelism.rank_offset,
        mimo_llm_world_size=language_parallelism.total_ranks,
    )


def prewarm_weighted_squared_relu(
    standard_provider: Any, language_parallelism: Any
) -> None:
    """Warm the weighted squared-ReLU functions before the MIMO model is allocated.

    Does nothing unless ``MCORE_INDUCTOR_PREWARM_WEIGHTED_RELU=1``. Ranks that do
    not own the language model, recipes the helper does not support and GPUs with
    too little free memory are skipped by the helper itself (it logs why). An
    error raised by the warmup itself propagates.

    Args:
        standard_provider: The Megatron-Bridge provider the MIMO provider was built from.
        language_parallelism: The language module's ``ModuleParallelismConfig``.

    Raises:
        RuntimeError: The prewarm is requested but ``inductor_prewarm`` is not
            importable, so this worker did not load the persistent cache shim.
        AttributeError: The provider or the parallelism config lacks a field the
            helper reads.
    """
    if os.environ.get(PREWARM_VAR) != "1":
        return
    try:
        # Deferred: optional, on sys.path only once the shim's sitecustomize ran.
        import inductor_prewarm
    except ImportError as exc:
        raise RuntimeError(
            f"{PREWARM_VAR}=1 but inductor_prewarm is not importable: the worker did "
            f"not load the persistent cache shim. Set {ENABLE_VAR}=1 on the driver."
        ) from exc
    inductor_prewarm.warmup(_prewarm_args(standard_provider, language_parallelism))
