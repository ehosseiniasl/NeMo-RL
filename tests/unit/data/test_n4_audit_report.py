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

import json
from html.parser import HTMLParser

import pytest

from tools.audit_n4_chat_template import write_report


class PreText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.parts = []
        self.current = []

    def handle_starttag(self, tag, attrs):
        if tag == "pre":
            self.active = True
            self.current = []

    def handle_endtag(self, tag):
        if tag == "pre":
            self.parts.append("".join(self.current))
            self.active = False

    def handle_data(self, text):
        if self.active:
            self.current.append(text)


@pytest.mark.parametrize(
    "text", ["line1\r\nline2", "\rprogress", "<script>&amp;</script>", "雪 🌍 e\u0301"]
)
def test_report_preserves_whole_trace(tmp_path, text):
    prefix = "<|im_start|>assistant\n<think>"
    context = "<|im_start|>user\n" + text + "<|im_end|>\n" + prefix
    answer = "</think>Answer.<|im_end|>"
    whole = context + answer
    record = {
        "name": "inspection",
        "thinking": True,
        "rendered": whole,
        "token_ids": list(range(len(whole))),
        "loss_mask": [0] * len(context) + [1] * len(answer),
        "segments": [{"loss": 0, "text": context}, {"loss": 1, "text": answer}],
        "generation_boundaries": [
            {"loss_start_char": len(context), "generation_prefix": prefix}
        ],
    }
    write_report([record], tmp_path)
    parser = PreText()
    parser.feed((tmp_path / "index.html").read_text())
    assert parser.parts[0] == whole
    assert json.loads((tmp_path / "examples.jsonl").read_text()) == record
