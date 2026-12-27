import pytest
import torch

import translator


def count_words(text):
    return len(text.split())


def test_short_text_is_not_split():
    text = "one two\n\nthree"
    assert translator.split_text(text, count_words, limit=3) == [text]


def test_long_text_is_packed_by_paragraph():
    text = "a b\n\nc d\n \ne f"
    assert translator.split_text(text, count_words, limit=4) == ["a b\n\nc d", "e f"]


def test_code_block_is_not_split():
    code = "```python\nx = 1\n\ny = 2\n```"
    text = f"a b c\n\n{code}\n\nd e f"
    assert translator.split_text(text, count_words, limit=4) == ["a b c", code, "d e f"]


def test_oversized_paragraph_is_kept_whole():
    assert translator.split_text("a b c d e\n\nf", count_words, limit=3) == ["a b c d e", "f"]


def test_unclosed_code_block_is_one_block():
    text = "a b c\n\n```python\nx = 1\n\ny = 2"
    assert translator.split_text(text, count_words, limit=3) == ["a b c", "```python\nx = 1\n\ny = 2"]


@pytest.mark.parametrize("available, free, expected", [
    (True, 5 * 1024 ** 3, "cuda"),
    (True, 5 * 1024 ** 3 - 1, "cpu"),
    (False, 0, "cpu"),
])
def test_select_device(monkeypatch, available, free, expected):
    warnings = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: (free, 16 * 1024 ** 3))
    monkeypatch.setattr(translator.ollm_logging, "warning", warnings.append)
    assert translator.select_device() == expected
    assert len(warnings) == (1 if available and expected == "cpu" else 0)
