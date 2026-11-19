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

import collections
import gc
import re
import sys
import types
import weakref
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import jinja2
import jinja2.ext
import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment
from jinja2.utils import Namespace

from nemo_rl.data.energon.startup_optimizations import jinja_lookup
from nemo_rl.data.energon.startup_optimizations.jinja_lookup import (
    apply,
    install_fast_lookup,
    prepare_chat_template_lookup,
)

ReferenceCalls = list[tuple[ImmutableSandboxedEnvironment, type, str]]

CHAT_TEMPLATE = """\
{%- set state = namespace(system_seen=false, turns=0) -%}
{%- if tools -%}
<tools>
{%- for tool in tools -%}
[{{ tool.function.name }}: {{ tool.function.description }} {{ tool.function.parameters | tojson }}]
{%- endfor -%}
</tools>
{%- endif -%}
{%- for message in messages -%}
{%- if message.role == "system" -%}{%- set state.system_seen = true -%}{%- endif -%}
{%- set state.turns = state.turns + 1 -%}
<|{{ message.role }}|>
{%- if message.content is string -%}
{{ message.content }}
{%- else -%}
{%- for part in message.content -%}
{%- if part.type == "text" -%}{{ part.text }}{%- else -%}<{{ part.type }}>{%- endif -%}
{%- endfor -%}
{%- endif -%}
{%- if message.reasoning_content -%}<think>{{ message.reasoning_content }}</think>{%- endif -%}
{%- if message.tool_calls is defined and message.tool_calls -%}
{%- for call in message.tool_calls -%}
<call>{{ call.function.name }}({{ call.function.arguments | tojson }})</call>
{%- endfor -%}
{%- endif -%}
<|end|>
{%- endfor -%}
{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}
[turns={{ state.turns }} system={{ state.system_seen }} keys={{ messages[0].keys() | list | join(",") }}]"""

EXPECTED_CHAT_TEXT = (
    '<tools>[lookup: Find a record {"type": "object"}]</tools>'
    "<|system|>Be brief.<|end|>"
    "<|user|>What is in <image>?<|end|>"
    '<|assistant|><think>look it up</think><call>lookup({"key": "a"})</call><|end|>'
    "<|tool|>42<|end|>"
    "<|assistant|>"
    "[turns=4 system=True keys=role,content]"
)


def _conversation() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "Be brief."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in "},
                {"type": "image"},
                {"type": "text", "text": "?"},
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "look it up",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "lookup", "arguments": {"key": "a"}},
                }
            ],
        },
        {"role": "tool", "content": "42"},
    ]


def _tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Find a record",
                "parameters": {"type": "object"},
            },
        }
    ]


@pytest.fixture
def reference_calls(monkeypatch: pytest.MonkeyPatch) -> ReferenceCalls:
    """Record every lookup that reaches the sandbox's own getattr."""
    calls: ReferenceCalls = []
    original = ImmutableSandboxedEnvironment.getattr

    def recording(
        environment: ImmutableSandboxedEnvironment, obj: Any, attribute: str
    ) -> Any:
        calls.append((environment, type(obj), attribute))
        return original(environment, obj, attribute)

    monkeypatch.setattr(ImmutableSandboxedEnvironment, "getattr", recording)
    # The spy preserves the standard policy; explicitly trust this instrumentation.
    monkeypatch.setitem(jinja_lookup._STANDARD_HOOKS, "getattr", recording)
    return calls


def _patched_environment(**options: Any) -> ImmutableSandboxedEnvironment:
    environment = ImmutableSandboxedEnvironment(**options)
    install_fast_lookup(environment)
    return environment


def _fast_path_misses(
    calls: ReferenceCalls, environment: ImmutableSandboxedEnvironment
) -> list[tuple[type, str]]:
    """Reference lookups on this environment that the specialization should answer."""
    return [
        (kind, attribute)
        for owner, kind, attribute in calls
        if owner is environment
        and (
            (kind is dict and attribute not in dir(dict))
            or (kind is Namespace and not attribute.startswith("_"))
        )
    ]


def _outcome(
    environment: ImmutableSandboxedEnvironment, source: str, **context: Any
) -> tuple[str, ...]:
    try:
        text = environment.from_string(source).render(**context)
    except Exception as error:
        return ("error", type(error).__name__, re.sub(r"0x[0-9a-f]+", "0x", str(error)))
    return ("value", re.sub(r"0x[0-9a-f]+", "0x", text))


class _DictWithClassAttribute(dict):
    role = "class-attribute"


class _NamespaceWithItems(Namespace):
    def __getitem__(self, name: str) -> str:
        return f"item-{name}"


def _call(value: int = 1) -> str:
    return f"called-{value}"


VALUE_FACTORIES: dict[str, Callable[[], Any]] = {
    "dict": lambda: {
        "role": "user",
        "content": "hi",
        "items": "key-named-items",
        "format": "key-named-format",
        "_private": "underscore-key",
        "__class__": "dunder-key",
        "call": _call,
        "nested": {"a": {"b": 1}},
        "none": None,
        "": "empty-name",
    },
    "empty_dict": dict,
    "namespace": lambda: Namespace(
        role="namespace-role",
        items="namespace-items",
        _private="underscore-attribute",
        call=_call,
        nested={"a": 1},
    ),
    "dict_subclass": lambda: _DictWithClassAttribute(role="key"),
    "ordered_dict": lambda: collections.OrderedDict(role="key", content="hi"),
    "default_dict": lambda: collections.defaultdict(lambda: "made-up", role="key"),
    "counter": lambda: collections.Counter(role=3),
    "mapping_proxy": lambda: types.MappingProxyType({"role": "key"}),
    "namespace_subclass": lambda: _NamespaceWithItems(role="namespace-role"),
    "object": lambda: types.SimpleNamespace(role="object-role", _private="hidden"),
    "list": lambda: [1, 2],
    "text": lambda: "text",
    "none": lambda: None,
}

ATTRIBUTES = (
    "role",
    "content",
    "missing",
    "items",
    "keys",
    "get",
    "pop",
    "update",
    "clear",
    "setdefault",
    "fromkeys",
    "format",
    "upper",
    "call",
    "nested",
    "none",
    "_private",
    "__class__",
    "__dict__",
    "__init__",
    "_Namespace__attrs",
)

LOOKUP_TEMPLATES = (
    "{{ value.NAME }}",
    "{{ value.NAME is defined }}",
    "{{ value.NAME() }}",
    "{{ value.NAME(2) }}",
    "{{ value.NAME.a }}",
    "{{ value.NAME | default('fallback') }}",
    "{% if value.NAME %}yes{% else %}no{% endif %}",
    "{% for item in value.NAME %}{{ item }};{% endfor %}",
    "{{ value | attr('NAME') }}",
    "{{ [value] | map(attribute='NAME') | list }}",
    "{% for item in [value, value] %}{{ item.NAME }}{{ loop.index }}{% endfor %}",
)


def test_install_changes_only_the_given_environment() -> None:
    untouched = ImmutableSandboxedEnvironment()
    environment = ImmutableSandboxedEnvironment()

    install_fast_lookup(environment)

    assert "getattr" in vars(environment)
    assert "getattr" not in vars(untouched)
    assert environment.getattr({"role": "user"}, "role") == "user"


@pytest.mark.parametrize(
    ("value", "source"),
    [
        ({"role": "user"}, "{{ value.role }}"),
        ({"role": "user"}, "{{ value.missing is defined }}"),
        ({"_private": 1, "": 2}, "{{ value._private }}"),
        ({"outer": {"inner": {"leaf": 1}}}, "{{ value.outer.inner.leaf }}"),
        (Namespace(role="user"), "{{ value.role }}"),
        (Namespace(role="user"), "{{ value.missing is defined }}"),
    ],
)
def test_exact_dict_and_namespace_lookups_skip_the_reference(
    value: Any, source: str, reference_calls: ReferenceCalls
) -> None:
    environment = _patched_environment()

    environment.from_string(source).render(value=value)

    assert reference_calls == []


@pytest.mark.parametrize(
    ("value", "attribute"),
    [
        ({"role": "user"}, "items"),
        ({"items": "key"}, "items"),
        ({"role": "user"}, "__class__"),
        (Namespace(role="user"), "_Namespace__attrs"),
        (Namespace(role="user"), "__class__"),
        (_DictWithClassAttribute(role="key"), "role"),
        (collections.OrderedDict(role="key"), "role"),
        (collections.defaultdict(str, role="key"), "role"),
        (_NamespaceWithItems(role="user"), "role"),
        ("text", "upper"),
        ([1, 2], "role"),
    ],
)
def test_other_lookups_reach_the_reference(
    value: Any, attribute: str, reference_calls: ReferenceCalls
) -> None:
    environment = _patched_environment()

    environment.from_string("{{ value." + attribute + " }}").render(value=value)

    assert reference_calls == [(environment, type(value), attribute)]


def test_missing_lookup_returns_the_environment_undefined() -> None:
    environment = _patched_environment(undefined=jinja2.StrictUndefined)
    message = {"role": "user"}
    state = Namespace(turns=1)

    for owner in (message, state):
        missing = environment.getattr(owner, "missing")
        assert type(missing) is jinja2.StrictUndefined
        assert missing._undefined_obj is owner
        assert missing._undefined_name == "missing"


@pytest.mark.parametrize(
    "undefined",
    [
        jinja2.Undefined,
        jinja2.StrictUndefined,
        jinja2.ChainableUndefined,
        jinja2.DebugUndefined,
    ],
)
@pytest.mark.parametrize("value_name", sorted(VALUE_FACTORIES))
def test_lookup_outcomes_match_the_reference_sandbox(
    undefined: type[jinja2.Undefined], value_name: str
) -> None:
    reference = ImmutableSandboxedEnvironment(undefined=undefined)
    candidate = _patched_environment(undefined=undefined)
    make_value = VALUE_FACTORIES[value_name]

    differences = []
    for attribute in ATTRIBUTES:
        for template in LOOKUP_TEMPLATES:
            source = template.replace("NAME", attribute)
            expected = _outcome(reference, source, value=make_value())
            actual = _outcome(candidate, source, value=make_value())
            if actual != expected:
                differences.append((source, expected, actual))

    assert differences == []


def test_chat_template_renders_the_same_text_on_the_fast_path(
    reference_calls: ReferenceCalls,
) -> None:
    options = {
        "trim_blocks": True,
        "lstrip_blocks": True,
        "extensions": [jinja2.ext.loopcontrols],
    }
    reference = ImmutableSandboxedEnvironment(**options)
    candidate = _patched_environment(**options)
    context = {
        "messages": _conversation(),
        "tools": _tools(),
        "add_generation_prompt": True,
    }

    expected = reference.from_string(CHAT_TEMPLATE).render(**context)
    actual = candidate.from_string(CHAT_TEMPLATE).render(**context)

    assert expected == EXPECTED_CHAT_TEXT
    assert actual == expected
    assert len(_fast_path_misses(reference_calls, reference)) > 20
    assert _fast_path_misses(reference_calls, candidate) == []


@pytest.fixture
def chat_template_utils() -> Iterator[types.ModuleType]:
    """Give each test an empty Transformers template cache and leave none behind."""
    from transformers.utils import chat_template_utils as module

    module._compile_jinja_template.cache_clear()
    yield module
    module._compile_jinja_template.cache_clear()


@pytest.fixture
def tokenizer(chat_template_utils: types.ModuleType) -> Any:
    """Build a word-level tokenizer in memory; nothing is downloaded."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(WordLevel({"[UNK]": 0, "hi": 1}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    fast.chat_template = CHAT_TEMPLATE
    return fast


def _render(tokenizer: Any) -> str:
    return tokenizer.apply_chat_template(
        _conversation(), tools=_tools(), tokenize=False, add_generation_prompt=True
    )


def test_apply_patches_the_environment_that_renders_the_chat_template(
    tokenizer: Any,
    chat_template_utils: types.ModuleType,
    reference_calls: ReferenceCalls,
) -> None:
    environment = chat_template_utils._compile_jinja_template(CHAT_TEMPLATE).environment
    before = _render(tokenizer)
    assert before == EXPECTED_CHAT_TEXT
    assert len(_fast_path_misses(reference_calls, environment)) > 20
    reference_calls.clear()

    apply(tokenizer.chat_template)
    after = _render(tokenizer)

    assert after == before
    assert _fast_path_misses(reference_calls, environment) == []


def test_apply_twice_renders_the_same_text(tokenizer: Any) -> None:
    before = _render(tokenizer)

    apply(tokenizer.chat_template)
    apply(tokenizer.chat_template)

    assert _render(tokenizer) == before


@pytest.mark.parametrize("chat_template", [None, {"default": "{{ messages }}"}])
def test_apply_rejects_a_template_that_is_not_a_string(
    chat_template: Any, chat_template_utils: types.ModuleType
) -> None:
    processor = types.SimpleNamespace(chat_template=chat_template)

    with pytest.raises(ValueError, match="chat.template"):
        apply(processor.chat_template)

    assert chat_template_utils._compile_jinja_template.cache_info().currsize == 0


def test_namespace_value_keeps_the_sandboxed_string_formatter() -> None:
    reference = ImmutableSandboxedEnvironment()
    candidate = _patched_environment()
    source = "{{ state.render(1) }}"

    def context() -> dict[str, Any]:
        return {"state": Namespace(render="{0.__class__}".format)}

    expected = _outcome(reference, source, **context())

    assert _outcome(candidate, source, **context()) == expected


def test_repeated_install_keeps_fallback_lookups_working() -> None:
    environment = ImmutableSandboxedEnvironment()
    template = environment.from_string("{{ text.upper() }}")

    for _ in range(sys.getrecursionlimit()):
        install_fast_lookup(environment)

    assert template.render(text="ready") == "READY"


def test_install_is_idempotent_and_reports_activation() -> None:
    environment = ImmutableSandboxedEnvironment()
    assert install_fast_lookup(environment)
    hook = environment.getattr
    for _ in range(10):
        assert not install_fast_lookup(environment)
        assert environment.getattr is hook


def test_concurrent_installs_do_not_stack() -> None:
    environment = ImmutableSandboxedEnvironment()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: install_fast_lookup(environment), range(80)))
    assert sum(results) == 1
    assert environment.from_string("{{ text.upper() }}").render(text="ok") == "OK"


def test_custom_sandbox_policy_is_rejected() -> None:
    class RestrictedEnvironment(ImmutableSandboxedEnvironment):
        def is_safe_attribute(self, obj: Any, attr: str, value: Any) -> bool:
            return False

    environment = RestrictedEnvironment()
    with pytest.raises(TypeError, match="standard HF sandbox"):
        install_fast_lookup(environment)
    assert (
        environment.from_string("{{ state.secret }}").render(
            state=Namespace(secret="private")
        )
        == ""
    )


@pytest.mark.parametrize("hook", list(jinja_lookup._STANDARD_HOOKS))
@pytest.mark.parametrize("already_installed", [False, True])
def test_instance_hook_changes_are_rejected(
    hook: str, already_installed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = ImmutableSandboxedEnvironment()
    if already_installed:
        install_fast_lookup(environment)
    foreign_hook = lambda *args: None
    monkeypatch.setattr(environment, hook, foreign_hook)
    with pytest.raises(TypeError):
        install_fast_lookup(environment)
    assert getattr(environment, hook) is foreign_hook


@pytest.mark.parametrize("hook", list(jinja_lookup._STANDARD_HOOKS))
def test_class_hook_changes_are_rejected(
    hook: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ImmutableSandboxedEnvironment, hook, lambda *args: None)
    with pytest.raises(TypeError, match="standard HF sandbox"):
        install_fast_lookup(ImmutableSandboxedEnvironment())


@pytest.mark.parametrize("formatter", ["format", "format_map"])
def test_namespace_formatter_cannot_traverse_private_attributes(formatter: str) -> None:
    source = "{{ state.render(value) }}"
    value = 1 if formatter == "format" else {"value": 1}
    format_string = "{0.__class__}" if formatter == "format" else "{value.__class__}"
    context = {
        "state": Namespace(render=getattr(format_string, formatter)),
        "value": value,
    }
    assert _outcome(_patched_environment(), source, **context) == _outcome(
        ImmutableSandboxedEnvironment(), source, **context
    )


def test_registry_does_not_retain_evicted_environments() -> None:
    environment = _patched_environment()
    reference = weakref.ref(environment)
    del environment
    gc.collect()
    assert reference() is None


def test_apply_requires_an_exact_string(chat_template_utils: types.ModuleType) -> None:
    class Template(str):
        pass

    with pytest.raises(ValueError, match="resolved string chat template"):
        apply(Template(CHAT_TEMPLATE))


@pytest.mark.parametrize("cache_action", ["clear", "evict"])
def test_reapply_recovers_after_cache_replacement(
    cache_action: str, tokenizer: Any, chat_template_utils: types.ModuleType
) -> None:
    assert apply(CHAT_TEMPLATE)
    original = chat_template_utils._compile_jinja_template(CHAT_TEMPLATE).environment
    if cache_action == "clear":
        chat_template_utils._compile_jinja_template.cache_clear()
    else:
        maximum = chat_template_utils._compile_jinja_template.cache_info().maxsize
        for index in range(maximum + 1):
            chat_template_utils._compile_jinja_template(f"template {index}")
    replacement = chat_template_utils._compile_jinja_template(CHAT_TEMPLATE).environment
    assert replacement is not original
    assert "getattr" not in vars(replacement)
    assert apply(CHAT_TEMPLATE)
    assert "getattr" in vars(replacement)
    assert _render(tokenizer) == EXPECTED_CHAT_TEXT


@pytest.mark.parametrize("prompt_format", ["nemotron6-moe", "processor_chat_template"])
def test_prepare_resolves_the_template_the_selected_renderer_uses(
    prompt_format: str, tokenizer: Any, chat_template_utils: types.ModuleType
) -> None:
    processor_source = CHAT_TEMPLATE + "processor"
    processor = types.SimpleNamespace(
        tokenizer=tokenizer, chat_template=processor_source
    )
    assert prepare_chat_template_lookup(processor, prompt_format=prompt_format)
    selected = CHAT_TEMPLATE if prompt_format == "nemotron6-moe" else processor_source
    other = processor_source if prompt_format == "nemotron6-moe" else CHAT_TEMPLATE
    assert "getattr" in vars(
        chat_template_utils._compile_jinja_template(selected).environment
    )
    assert "getattr" not in vars(
        chat_template_utils._compile_jinja_template(other).environment
    )
    assert not prepare_chat_template_lookup(processor, prompt_format=prompt_format)


def test_default_format_is_never_patched(chat_template_utils: types.ModuleType) -> None:
    assert not prepare_chat_template_lookup(
        object(), prompt_format="nemotron-h-5p5-reasoning"
    )
    assert chat_template_utils._compile_jinja_template.cache_info().currsize == 0


def test_template_mapping_resolves_the_hf_default(
    tokenizer: Any, chat_template_utils: types.ModuleType
) -> None:
    tokenizer.chat_template = {"default": CHAT_TEMPLATE, "tool_use": "unused"}
    processor = types.SimpleNamespace(
        tokenizer=tokenizer,
        chat_template={"default": CHAT_TEMPLATE, "alternate": "other"},
    )
    assert prepare_chat_template_lookup(processor, prompt_format="nemotron6-moe")
    assert not prepare_chat_template_lookup(
        processor, prompt_format="processor_chat_template"
    )
    assert chat_template_utils._compile_jinja_template.cache_info().currsize == 1


def test_processor_mapping_without_default_is_rejected() -> None:
    processor = types.SimpleNamespace(chat_template={"alternate": CHAT_TEMPLATE})
    with pytest.raises(ValueError, match="default entry"):
        prepare_chat_template_lookup(processor, prompt_format="processor_chat_template")
