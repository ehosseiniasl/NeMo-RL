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

"""Specialize lookups in the standard HF Jinja sandbox."""

import logging
import os
import threading
import weakref
from collections.abc import Callable
from typing import Any

from jinja2.sandbox import ImmutableSandboxedEnvironment
from jinja2.utils import Namespace
from transformers.utils import chat_template_utils

_DICT_ATTRIBUTES = frozenset(dir(dict))
_STANDARD_HOOKS = {
    name: getattr(ImmutableSandboxedEnvironment, name)
    for name in ("getattr", "is_safe_attribute", "wrap_str_format", "unsafe_undefined")
}
_G_INSTALLED: weakref.WeakKeyDictionary[
    ImmutableSandboxedEnvironment, weakref.ReferenceType[Callable[[Any, str], Any]]
] = weakref.WeakKeyDictionary()
_G_INSTALL_LOCK = threading.RLock()
logger = logging.getLogger(__name__)


def _reset_install_lock_after_fork() -> None:
    global _G_INSTALL_LOCK
    _G_INSTALL_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_install_lock_after_fork)


def install_fast_lookup(environment: ImmutableSandboxedEnvironment) -> bool:
    """Specialize a standard sandbox once; return whether this call installed it.

    Custom environment types and instance-level safety hooks are unsupported.
    Weak references keep evicted template environments collectable.
    """
    with _G_INSTALL_LOCK:
        return _install_fast_lookup(environment)


def _install_fast_lookup(environment: ImmutableSandboxedEnvironment) -> bool:
    if type(environment) is not ImmutableSandboxedEnvironment or any(
        getattr(ImmutableSandboxedEnvironment, name) is not original
        or (name != "getattr" and name in vars(environment))
        for name, original in _STANDARD_HOOKS.items()
    ):
        raise TypeError("Fast chat-template lookup requires the standard HF sandbox.")
    installed = _G_INSTALLED.get(environment)
    if installed is not None:
        if environment.getattr is not installed():
            raise TypeError("The installed chat-template lookup was replaced.")
        return False
    if "getattr" in vars(environment):
        raise TypeError("Fast chat-template lookup cannot replace a custom getattr.")
    reference = environment.getattr

    def lookup(obj: Any, attribute: str) -> Any:
        if type(obj) is dict and attribute not in _DICT_ATTRIBUTES:
            try:
                return obj[attribute]
            except KeyError:
                return environment.undefined(obj=obj, name=attribute)
        if type(obj) is Namespace and not attribute.startswith("_"):
            try:
                value = getattr(obj, attribute)
            except AttributeError:
                return environment.undefined(obj=obj, name=attribute)
            formatter = environment.wrap_str_format(value)
            return formatter if formatter is not None else value
        return reference(obj, attribute)

    environment.getattr = lookup
    _G_INSTALLED[environment] = weakref.ref(lookup)
    return True


def apply(source: str) -> bool:
    """Install on the HF cache entry for an explicitly resolved template string.

    The environment is shared by all renderers of this string in this process.
    Call again after cache eviction or clearing to specialize the new entry.
    """
    if type(source) is not str:
        raise ValueError("Fast lookup requires a resolved string chat template.")
    template = chat_template_utils._compile_jinja_template(source)
    return install_fast_lookup(template.environment)


def prepare_chat_template_lookup(processor: Any, *, prompt_format: str) -> bool:
    """Resolve the training renderer's template and report a fresh installation.

    Run in each Ray policy worker at adapter construction and in each Energon
    worker before preencoding a sample, so cache eviction between samples heals.
    The H5P5 template uses subscripts and retains its standard lookup function.
    """
    if prompt_format == "nemotron-h-5p5-reasoning":
        return False
    if prompt_format == "processor_chat_template":
        source = processor.chat_template
        if isinstance(source, dict):
            if "default" not in source:
                raise ValueError("The processor chat template needs a default entry.")
            source = source["default"]
    elif prompt_format == "nemotron6-moe":
        source = processor.tokenizer.get_chat_template()
    else:
        raise ValueError(f"Unsupported Nemotron prompt format {prompt_format!r}.")
    installed = apply(source)
    if installed:
        logger.info("Enabled fast Jinja lookups for prompt format %s.", prompt_format)
    return installed
