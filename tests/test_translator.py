import threading
import time

import pytest
import torch
from transformers import BatchFeature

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


def test_one_line_fence_does_not_open_a_code_block():
    code = "```python\nx = 1\n\ny = 2\n```"
    text = f"```pip install x```\n\na b c\n\n{code}"
    assert translator.split_text(text, count_words, limit=3) == ["```pip install x```", "a b c", code]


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


EOS, END_OF_TURN = 1, 106


class FakeTokenizer:
    eos_token_id = EOS

    def convert_tokens_to_ids(self, token):
        assert token == "<end_of_turn>"
        return END_OF_TURN

    def __call__(self, text, **kwargs):
        return BatchFeature({"input_ids": text.split()})


class FakeProcessor:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.messages = []

    def apply_chat_template(self, messages, **kwargs):
        self.messages.append(messages)
        return BatchFeature({"input_ids": torch.tensor([[7, 8, 9]])})

    def decode(self, ids, **kwargs):
        assert not {7, 8, 9} & set(ids.tolist())
        return f" T{len(self.messages)}\n"


class FakeModel:
    device = torch.device("cpu")

    def __init__(self, output=(50, END_OF_TURN)):
        self.output = list(output)
        self.kwargs = None

    def eval(self):
        return self

    def generate(self, input_ids, **kwargs):
        self.kwargs = kwargs
        return torch.cat([input_ids, torch.tensor([self.output])], dim=1)


@pytest.fixture
def fake(monkeypatch):
    processor, model = FakeProcessor(), FakeModel()
    monkeypatch.setattr(translator, "_processor", processor)
    monkeypatch.setattr(translator, "_model", model)
    return processor, model


@pytest.mark.parametrize("src, tgt", [("ja", "en"), ("en", "ja")])
def test_translate_request(fake, src, tgt):
    processor, model = fake
    assert translator.translate("\nhello\n", src, tgt) == "T1"
    content = processor.messages[0][0]["content"]
    assert len(content) == 1
    assert content[0]["type"] == "text"
    assert (content[0]["source_lang_code"], content[0]["target_lang_code"]) == (src, tgt)
    assert set(model.kwargs["eos_token_id"]) == {EOS, END_OF_TURN}
    assert model.kwargs["do_sample"] is False
    assert model.kwargs["disable_compile"] is True
    assert model.kwargs["max_new_tokens"] == 2048


def test_long_text_is_joined_with_blank_line(fake):
    text = "a " * 1000 + "\n\n" + "b " * 1000
    assert translator.translate(text, "en", "ja") == "T1\n\nT2"


@pytest.mark.parametrize("text", ["", " \n"])
def test_blank_text_skips_model(monkeypatch, text):
    monkeypatch.setattr(translator, "load_translator", lambda: pytest.fail("loaded"))
    assert translator.translate(text, "ja", "en") == text


def test_unsupported_language_skips_model(monkeypatch):
    monkeypatch.setattr(translator, "load_translator", lambda: pytest.fail("loaded"))
    with pytest.raises(NotImplementedError):
        translator.translate("bonjour", "fr", "en")


@pytest.mark.parametrize("last, expected", [(50, 1), (END_OF_TURN, 0)])
def test_warns_only_when_truncated(fake, monkeypatch, last, expected):
    warnings = []
    monkeypatch.setattr(translator.ollm_logging, "warning", warnings.append)
    fake[1].output = [50] * 2047 + [last]
    translator.translate("hello", "en", "ja")
    assert len(warnings) == expected


@pytest.fixture
def loaders(monkeypatch):
    calls = []

    def load_model(model_id, **kwargs):
        calls.append((model_id, kwargs))
        time.sleep(0.05)
        return FakeModel()

    monkeypatch.setattr(translator, "_processor", None)
    monkeypatch.setattr(translator, "_model", None)
    monkeypatch.setattr(translator.AutoProcessor, "from_pretrained", lambda *a, **k: FakeProcessor())
    monkeypatch.setattr(translator.AutoModelForImageTextToText, "from_pretrained", load_model)
    return calls


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_load_options(loaders, monkeypatch, device):
    monkeypatch.setattr(translator, "select_device", lambda: device)
    translator.load_translator()
    model_id, kwargs = loaders[0]
    assert model_id == "google/translategemma-4b-it"
    assert kwargs["dtype"] == torch.bfloat16
    if device == "cuda":
        config = kwargs["quantization_config"]
        assert kwargs["device_map"] == {"": 0}
        assert config.load_in_4bit
        assert config.bnb_4bit_quant_type == "nf4"
        assert config.bnb_4bit_compute_dtype == torch.bfloat16
    else:
        assert kwargs["device_map"] == "cpu"
        assert "quantization_config" not in kwargs


def test_concurrent_load_happens_once(loaders, monkeypatch):
    monkeypatch.setattr(translator, "select_device", lambda: "cpu")
    threads = [threading.Thread(target=translator.load_translator) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(loaders) == 1


def test_load_can_be_retried_after_failure(loaders, monkeypatch):
    monkeypatch.setattr(translator, "select_device", lambda: "cpu")
    working = translator.AutoModelForImageTextToText.from_pretrained

    def fail(*args, **kwargs):
        raise OSError("gated repo")

    monkeypatch.setattr(translator.AutoModelForImageTextToText, "from_pretrained", fail)
    with pytest.raises(OSError):
        translator.load_translator()
    assert translator._processor is None and translator._model is None
    monkeypatch.setattr(translator.AutoModelForImageTextToText, "from_pretrained", working)
    translator.load_translator()
    assert translator._model is not None
