import gradio as gr
import pytest
import torch
from transformers import BatchFeature

import model_manager.tformers as tformers


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    # Importing ollm_app launches the server and rewrites the added-model lists.
    tmp_path = tmp_path_factory.mktemp("models")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gr.Blocks, "launch", lambda *args, **kwargs: None)
        mp.setattr(tformers, "add_tfs_models_txt", str(tmp_path / "add.txt"))
        mp.setattr(tformers, "add_tfs_models_store_txt", str(tmp_path / "store.txt"))
        import ollm_app
        yield ollm_app


class FakeProcessor:
    tokenizer = None

    def __init__(self):
        self.messages = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return BatchFeature({"input_ids": torch.tensor([[1, 2]])})

    def decode(self, ids, **kwargs):
        return "answer"


class FakeModel:
    device = torch.device("cpu")

    def generate(self, input_ids, **kwargs):
        return torch.cat([input_ids, torch.tensor([[3]])], dim=1)


@pytest.mark.parametrize("image, expected", [(None, ["text"]), ("image", ["image", "text"])])
def test_gemma3_receives_image_only_when_given(app, monkeypatch, image, expected):
    processor = FakeProcessor()
    monkeypatch.setattr(app.TransformersLLM, "download_model", lambda *a, **k: app.LLMConfig.DOWNLOAD_COMPLETE)
    monkeypatch.setattr(app.TransformersLLM, "get_model", lambda *a, **k: FakeModel())
    monkeypatch.setattr(app.TransformersLLM, "get_tokenizer", lambda *a, **k: processor)
    monkeypatch.setattr(app, "selected_tab", app.methods_tabs[0])
    for key in list(app.model_cache):
        monkeypatch.setitem(app.model_cache, key, None)

    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": ""}]
    result = app.ollm_inference(history, "google/gemma-3-4b-it", "", "", "", "hi", "", image, 8, 0.7, 50, 1.0, 1.1, False)

    user_message = [m for m in processor.messages if m["role"] == "user"][0]
    assert [item["type"] for item in user_message["content"]] == expected
    assert result[1][-1]["content"] == "answer"


def fail(*args, **kwargs):
    raise OSError("gated repo")


def test_translation_box_is_shown_when_load_fails(app, monkeypatch):
    monkeypatch.setattr(app, "load_translator", fail)
    _, box, *status = app.translate_change(True)
    assert box["visible"] is True
    assert all("could not be loaded" in text for text in status)


def test_translation_failure_is_shown_to_user(app, monkeypatch):
    monkeypatch.setattr(app, "translate", fail)
    with pytest.raises(gr.Error, match="gated repo"):
        app.user("こんにちは", [], True)


def test_inference_runs_only_after_user_step_succeeds(app):
    steps = [fn for fn in app.block.fns.values() if fn.name == "ollm_inference"]
    assert len(steps) == 2
    assert all(fn.trigger_only_on_success for fn in steps)
