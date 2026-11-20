# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
import logging
import re
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace

import pytest

from nemo_rl.utils import mcore_persistent_cache as mpc

# Spelled out, not read from the module: these are the names users export, and
# the last four are Megatron-LM's own.
ENABLE = "NRL_MCORE_PERSISTENT_CACHE"
SHIM_DIR = "NRL_MCORE_CACHE_SHIM_DIR"
PREWARM = "MCORE_INDUCTOR_PREWARM_WEIGHTED_RELU"
INDUCTOR_REPLAY = "MCORE_INDUCTOR_AUTOTUNE_RESTART_CACHE"
CUTE_FILE = "MCORE_CUTE_DSL_FILE_CACHE"
CUTE_AOT = "MCORE_CUTE_DSL_AOT_CACHE"


@pytest.fixture
def clean_env(monkeypatch):
    for var in (
        ENABLE,
        SHIM_DIR,
        PREWARM,
        INDUCTOR_REPLAY,
        CUTE_FILE,
        CUTE_AOT,
        "MCORE_CACHE_DIR",
        "MCORE_CACHE_MODE",
        "TRITON_CACHE_AUTOTUNING",
        "PYTHONPATH",
    ):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


@pytest.fixture
def shim(tmp_path, clean_env):
    path = tmp_path / "shim"
    path.mkdir()
    (path / "sitecustomize.py").write_text("")
    clean_env.setenv(SHIM_DIR, str(path))
    return path


def _is_megatron(name):
    return name == "megatron" or name.startswith("megatron.")


@pytest.fixture
def megatron_unloaded():
    """Takes megatron out of sys.modules for one test, then puts it back as it was."""
    saved = {name: mod for name, mod in sys.modules.items() if _is_megatron(name)}
    for name in saved:
        del sys.modules[name]
    yield
    # Also drops what the test left: find_spec("megatron.core") imports the parent.
    for name in [name for name in sys.modules if _is_megatron(name)]:
        del sys.modules[name]
    sys.modules.update(saved)


def _worker_env(shim, **driver_values):
    """All a worker gets with the cache on, given the driver's own switch values."""
    # No TRITON_CACHE_AUTOTUNING: in Mamba's deterministic mode it changes the kernels.
    defaults = {INDUCTOR_REPLAY: "1", CUTE_FILE: "0", CUTE_AOT: "0"}
    return {**defaults, **driver_values, "PYTHONPATH": str(shim)}


def test_off_unless_requested(clean_env):
    assert mpc.enabled() is False
    assert mpc.worker_env_overrides() == {}


@pytest.mark.parametrize("value", ["1", "true", "True", "yes", "on", " 1 "])
def test_on_spellings(shim, clean_env, value):
    clean_env.setenv(ENABLE, value)
    assert mpc.enabled() is True
    assert mpc.worker_env_overrides() == _worker_env(shim)


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off", " OFF "])
def test_off_spellings(clean_env, value):
    clean_env.setenv(ENABLE, value)
    assert mpc.enabled() is False
    assert mpc.worker_env_overrides() == {}


@pytest.mark.parametrize("value", ["ture", "2", "enable"])
def test_unrecognised_flag_value_is_an_error(clean_env, value):
    clean_env.setenv(ENABLE, value)
    with pytest.raises(ValueError, match=ENABLE):
        mpc.enabled()
    with pytest.raises(ValueError, match=ENABLE):
        mpc.worker_env_overrides()


def test_cache_on_gives_exactly_the_worker_defaults_and_the_shim(
    shim, clean_env, caplog
):
    # Neither MCORE_CACHE_DIR nor MCORE_CACHE_MODE: the cache baked into the image.
    clean_env.setenv(ENABLE, "1")
    with caplog.at_level(logging.WARNING, logger=mpc.__name__):
        env = mpc.worker_env_overrides()
    assert env == _worker_env(shim)
    assert caplog.records == []


def test_other_driver_variables_are_not_copied(shim, clean_env):
    # A returned key replaces the recipe's value in the worker, and the worker
    # inherits the driver's environment anyway.
    clean_env.setenv(ENABLE, "1")
    clean_env.setenv("MCORE_CACHE_DIR", "/lustre/ns")
    clean_env.setenv("MCORE_CACHE_MODE", "write")
    clean_env.setenv("TRITON_CACHE_AUTOTUNING", "1")
    clean_env.setenv(PREWARM, "1")
    assert mpc.worker_env_overrides() == _worker_env(shim)


@pytest.mark.parametrize("value", ["0", ""])
def test_driver_value_wins_for_the_inductor_switch(shim, clean_env, value):
    # Set but empty is a driver value too: the shim reads anything but "1" as off.
    clean_env.setenv(ENABLE, "1")
    clean_env.setenv(INDUCTOR_REPLAY, value)
    assert mpc.worker_env_overrides() == _worker_env(shim, **{INDUCTOR_REPLAY: value})


@pytest.mark.parametrize("on", [(CUTE_FILE,), (CUTE_AOT,), (CUTE_FILE, CUTE_AOT)])
def test_driver_cute_value_wins_with_one_warning_naming_it(shim, clean_env, caplog, on):
    clean_env.setenv(ENABLE, "1")
    for var in on:
        clean_env.setenv(var, "1")
    with caplog.at_level(logging.WARNING, logger=mpc.__name__):
        env = mpc.worker_env_overrides()
    assert env == _worker_env(shim, **dict.fromkeys(on, "1"))
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    for var in (CUTE_FILE, CUTE_AOT):
        assert (var in record.getMessage()) == (var in on)


@pytest.mark.parametrize("value", ["0", "true"])
def test_cute_value_other_than_one_is_not_warned_about(shim, clean_env, caplog, value):
    # The shim turns a CuTe cache on only for exactly "1".
    clean_env.setenv(ENABLE, "1")
    clean_env.setenv(CUTE_FILE, value)
    clean_env.setenv(CUTE_AOT, value)
    with caplog.at_level(logging.WARNING, logger=mpc.__name__):
        env = mpc.worker_env_overrides()
    assert env == _worker_env(shim, **{CUTE_FILE: value, CUTE_AOT: value})
    assert caplog.records == []


def test_write_mode_without_a_cache_dir_is_an_error(shim, clean_env):
    clean_env.setenv(ENABLE, "1")
    clean_env.setenv("MCORE_CACHE_MODE", "write")
    with pytest.raises(ValueError, match="MCORE_CACHE_DIR"):
        mpc.worker_env_overrides()
    clean_env.setenv("MCORE_CACHE_DIR", "")  # set but empty is still no directory
    with pytest.raises(ValueError, match="MCORE_CACHE_DIR"):
        mpc.worker_env_overrides()


@pytest.mark.parametrize("mode", ["writ", "READ", "", " write"])
def test_unknown_cache_mode_is_an_error(shim, clean_env, mode):
    # Padding is an error too: the shim compares the raw value and turns the
    # cache off, with only a stderr line, for anything but read or write.
    clean_env.setenv(ENABLE, "1")
    clean_env.setenv("MCORE_CACHE_DIR", "/lustre/ns")
    clean_env.setenv("MCORE_CACHE_MODE", mode)
    with pytest.raises(ValueError, match="expected read or write"):
        mpc.worker_env_overrides()


@pytest.mark.parametrize("mode", ["writ", "write"])
def test_cache_variables_are_not_checked_when_the_cache_is_off(clean_env, mode):
    # A launcher may export these for other jobs; with the flag off they are ignored.
    clean_env.setenv("MCORE_CACHE_MODE", mode)
    assert mpc.worker_env_overrides() == {}


def test_worker_pythonpath_has_the_shim_first_and_keeps_the_existing_one(
    shim, clean_env
):
    clean_env.setenv(ENABLE, "1")
    clean_env.setenv("PYTHONPATH", "/existing/a:/existing/b")
    env = mpc.worker_env_overrides()
    assert env["PYTHONPATH"] == f"{shim}:/existing/a:/existing/b"


def test_worker_pythonpath_is_the_shim_alone_without_an_existing_one(shim, clean_env):
    clean_env.setenv(ENABLE, "1")
    assert mpc.worker_env_overrides()["PYTHONPATH"] == str(shim)
    # Set but empty adds no separator: an empty entry is the working directory.
    clean_env.setenv("PYTHONPATH", "")
    assert mpc.worker_env_overrides()["PYTHONPATH"] == str(shim)


@pytest.mark.parametrize("has_folder", [False, True])
def test_missing_shim_raises(tmp_path, clean_env, has_folder):
    folder = tmp_path / "not_a_shim"
    if has_folder:
        folder.mkdir()
    clean_env.setenv(ENABLE, "1")
    clean_env.setenv(SHIM_DIR, str(folder))
    with pytest.raises(FileNotFoundError, match=re.escape(str(folder))):
        mpc.worker_env_overrides()


def test_shim_found_next_to_the_megatron_core_checkout(
    tmp_path, clean_env, megatron_unloaded
):
    root = tmp_path / "Megatron-LM"
    (root / "megatron/core").mkdir(parents=True)
    # Finding the checkout must not import megatron.core, which pulls in torch.
    (root / "megatron/core/__init__.py").write_text("raise ImportError('imported')")
    # Spelled out, not SHIM_RELATIVE_PATH: this is where Megatron-LM keeps the shim.
    shim = root / "tools/persistent_cache/_triton_patch_shim"
    shim.mkdir(parents=True)
    (shim / "sitecustomize.py").write_text("")
    clean_env.syspath_prepend(str(root))

    assert mpc.shim_dir() == str(shim)
    clean_env.setenv(SHIM_DIR, "")  # set but empty counts as unset
    assert mpc.shim_dir() == str(shim)


@pytest.mark.parametrize("spec", [None, ModuleSpec("megatron.core", None)])
def test_megatron_core_without_a_file_raises_with_the_hint(clean_env, spec):
    # None: megatron.core is not importable. No origin: a namespace package, which
    # is importable but has no file to find the checkout from.
    clean_env.setattr(mpc.importlib.util, "find_spec", lambda name: spec)
    with pytest.raises(ModuleNotFoundError, match=SHIM_DIR):
        mpc.shim_dir()


@pytest.mark.parametrize("pythonpath", ["{shim}", "{shim}:/other", "/a:{shim}:/b"])
def test_shim_as_a_pythonpath_entry_passes_the_worker_check(
    shim, clean_env, pythonpath
):
    clean_env.setenv("PYTHONPATH", pythonpath.format(shim=shim))
    mpc.require_shim_on_pythonpath()


def test_worker_env_passes_the_worker_check(shim, clean_env):
    clean_env.setenv(ENABLE, "1")
    clean_env.setenv("PYTHONPATH", "/existing")
    clean_env.setenv("PYTHONPATH", mpc.worker_env_overrides()["PYTHONPATH"])
    mpc.require_shim_on_pythonpath()


@pytest.mark.parametrize(
    "pythonpath", [None, "", "/other", "{shim}_old", "{shim}/sub", "/prefix{shim}"]
)
def test_worker_without_the_shim_on_pythonpath_is_an_error(shim, clean_env, pythonpath):
    # The flag reached this worker only, as it does from the recipe's env_vars.
    # An entry that merely contains the shim's path does not count.
    if pythonpath is not None:
        clean_env.setenv("PYTHONPATH", pythonpath.format(shim=shim))
    with pytest.raises(
        RuntimeError, match="driver's environment before init_ray"
    ) as excinfo:
        mpc.require_shim_on_pythonpath()
    # A shim folder set only in the recipe ends here too: the message names the
    # folder it looked for, both variables and the recipe block not to use.
    for named in (str(shim), ENABLE, SHIM_DIR, "policy.megatron_cfg.env_vars"):
        assert named in str(excinfo.value)


def test_worker_check_lets_the_shim_lookup_errors_through(tmp_path, clean_env):
    # The flag set only in the recipe, on a Megatron-LM without the shim: the
    # worker must stop, not start with no cache of either kind.
    clean_env.setenv(SHIM_DIR, str(tmp_path / "nowhere"))
    with pytest.raises(FileNotFoundError, match="nowhere"):
        mpc.require_shim_on_pythonpath()
    clean_env.delenv(SHIM_DIR)
    clean_env.setattr(mpc.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ModuleNotFoundError, match=SHIM_DIR):
        mpc.require_shim_on_pythonpath()


@pytest.fixture
def prewarm_calls(clean_env):
    """Makes inductor_prewarm importable; returns the args of each warmup call."""
    calls = []

    def warmup(args):
        calls.append(args)
        return True  # as Megatron-LM's helper does once it has warmed up

    helper = ModuleType("inductor_prewarm")
    helper.warmup = warmup
    clean_env.setitem(sys.modules, "inductor_prewarm", helper)
    return calls


@pytest.fixture
def squared_relu(megatron_unloaded):
    """A stand-in megatron.core.activations in sys.modules; returns its squared_relu."""

    def activation(x):
        return x

    for name in ("megatron", "megatron.core", "megatron.core.activations"):
        sys.modules[name] = ModuleType(name)
    sys.modules["megatron.core.activations"].squared_relu = activation
    return activation


@pytest.fixture
def provider(squared_relu):
    # A different value per field (the flags too), so that a field read from the
    # wrong attribute shows.
    return SimpleNamespace(
        bf16="bf16",
        activation_func=squared_relu,
        use_fused_weighted_squared_relu="fused",
        num_moe_experts=128,
        use_te_activation_func="te_activation",
        moe_apply_probs_on_input="probs_on_input",
        activation_func_tanh_clamp_scale=10.0,
        moe_ffn_hidden_size=4096,
    )


@pytest.fixture
def language():
    return SimpleNamespace(
        expert_tensor_parallel_size=2, rank_offset=32, total_ranks=16
    )


@pytest.mark.parametrize("value", [None, "0", "", "true", " 1"])
def test_prewarm_does_nothing_unless_its_variable_is_exactly_one(
    clean_env, prewarm_calls, provider, language, value
):
    clean_env.setenv(ENABLE, "1")  # the cache being on does not turn the prewarm on
    if value is not None:
        clean_env.setenv(PREWARM, value)
    mpc.prewarm_weighted_squared_relu(provider, language)
    assert prewarm_calls == []


def test_prewarm_needs_only_an_importable_helper(
    clean_env, prewarm_calls, provider, language
):
    # The cache flag is unset: a launcher that sources Megatron-LM's enable.sh
    # loads the shim without it.
    clean_env.setenv(PREWARM, "1")
    # The helper's own result is not passed on: the setup does not read one.
    assert mpc.prewarm_weighted_squared_relu(provider, language) is None
    assert len(prewarm_calls) == 1


def test_prewarm_without_the_shim_is_an_error(clean_env, provider, language):
    clean_env.setenv(PREWARM, "1")
    clean_env.setitem(sys.modules, "inductor_prewarm", None)  # import raises
    with pytest.raises(RuntimeError, match=ENABLE) as excinfo:
        mpc.prewarm_weighted_squared_relu(provider, language)
    assert isinstance(excinfo.value.__cause__, ImportError)


@pytest.mark.parametrize(
    "error, reported_as", [("ImportError", RuntimeError), ("ValueError", ValueError)]
)
def test_helper_that_fails_while_it_is_imported(
    tmp_path, clean_env, provider, language, error, reported_as
):
    # Only an ImportError is taken as "no shim"; any other error is the helper's own.
    (tmp_path / "inductor_prewarm.py").write_text(f"raise {error}('broken')")
    clean_env.syspath_prepend(str(tmp_path))
    clean_env.delitem(sys.modules, "inductor_prewarm", raising=False)
    clean_env.setenv(PREWARM, "1")
    with pytest.raises(reported_as):
        mpc.prewarm_weighted_squared_relu(provider, language)


def test_import_error_inside_the_warmup_is_not_blamed_on_the_shim(
    clean_env, provider, language
):
    def warmup(args):
        raise ImportError("torch")  # the helper imports torch only once it runs

    helper = ModuleType("inductor_prewarm")
    helper.warmup = warmup
    clean_env.setitem(sys.modules, "inductor_prewarm", helper)
    clean_env.setenv(PREWARM, "1")
    with pytest.raises(ImportError, match="torch"):
        mpc.prewarm_weighted_squared_relu(provider, language)


def test_prewarm_passes_exactly_the_fields_the_helper_reads(
    clean_env, prewarm_calls, provider, language
):
    clean_env.setenv(PREWARM, "1")
    mpc.prewarm_weighted_squared_relu(provider, language)
    (args,) = prewarm_calls
    assert vars(args) == {
        "bf16": "bf16",
        "squared_relu": True,
        "use_fused_weighted_squared_relu": "fused",
        "num_experts": 128,  # TransformerConfig.num_moe_experts
        "use_te_activation_func": "te_activation",
        "moe_apply_probs_on_input": "probs_on_input",
        "activation_func_tanh_clamp_scale": 10.0,
        "moe_ffn_hidden_size": 4096,
        "expert_tensor_parallel_size": 2,
        "mimo_llm_offset": 32,  # ModuleParallelismConfig.rank_offset
        "mimo_llm_world_size": 16,  # ModuleParallelismConfig.total_ranks
    }


def test_prewarm_reports_another_activation_function(
    clean_env, prewarm_calls, provider, language
):
    clean_env.setenv(PREWARM, "1")
    provider.activation_func = lambda x: x
    mpc.prewarm_weighted_squared_relu(provider, language)
    assert prewarm_calls[0].squared_relu is False  # the helper then skips the warmup


@pytest.mark.parametrize(
    "field",
    [
        "bf16",
        "activation_func",
        "use_fused_weighted_squared_relu",
        "num_moe_experts",
        "use_te_activation_func",
        "moe_apply_probs_on_input",
        "activation_func_tanh_clamp_scale",
        "moe_ffn_hidden_size",
    ],
)
def test_prewarm_fails_on_a_provider_without_a_field(
    clean_env, prewarm_calls, provider, language, field
):
    # A renamed field must stop the setup, not turn the prewarm into a silent skip.
    clean_env.setenv(PREWARM, "1")
    delattr(provider, field)
    with pytest.raises(AttributeError, match=f"'{field}'"):
        mpc.prewarm_weighted_squared_relu(provider, language)
    assert prewarm_calls == []


@pytest.mark.parametrize(
    "field", ["expert_tensor_parallel_size", "rank_offset", "total_ranks"]
)
def test_prewarm_fails_on_a_parallelism_config_without_a_field(
    clean_env, prewarm_calls, provider, language, field
):
    clean_env.setenv(PREWARM, "1")
    delattr(language, field)
    with pytest.raises(AttributeError, match=f"'{field}'"):
        mpc.prewarm_weighted_squared_relu(provider, language)
    assert prewarm_calls == []
