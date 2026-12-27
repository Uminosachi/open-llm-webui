import pytest
import torch

import model_manager.tformers as tformers
from model_manager.llava import LlavaLLM, get_llava_ollm_model_ids
from model_manager.tformers import TransformersLLM
from registry import MODEL_REGISTRY, get_llm_class

TEXT_MODEL_IDS = [
    "microsoft/Phi-4-mini-instruct",
    "nvidia/Llama3-ChatQA-1.5-8B",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "Rakuten/RakutenAI-7B-chat",
    "rinna/youri-7b-chat",
]


@pytest.mark.parametrize("name", ["Phi-3", "MiniCPM", "Llama-3.2", "TinyLLaVA"])
def test_unsupported_llava_models_are_not_listed(name):
    assert not [model_id for model_id in get_llava_ollm_model_ids() if name in model_id]


def test_listed_llava_models_have_a_multimodal_class():
    for model_id in get_llava_ollm_model_ids():
        assert get_llm_class(model_id) is not MODEL_REGISTRY["default"], model_id
        assert LlavaLLM.get_llm_instance(model_id).multimodal_image, model_id


def test_text_model_ids_are_listed(monkeypatch, tmp_path):
    monkeypatch.setattr(tformers, "add_tfs_models_txt", str(tmp_path / "add.txt"))
    monkeypatch.setattr(tformers, "add_tfs_models_store_txt", str(tmp_path / "store.txt"))
    assert set(TEXT_MODEL_IDS) <= set(tformers.get_ollm_model_ids())


@pytest.mark.parametrize("manager, model_id", (
    [(TransformersLLM, model_id) for model_id in TEXT_MODEL_IDS]
    + [(LlavaLLM, model_id) for model_id in get_llava_ollm_model_ids()]
))
def test_cpu_execution_uses_float32(manager, model_id):
    model_kwargs = manager.get_llm_instance(model_id, cpu_execution_chk=True).model_kwargs
    assert model_kwargs["dtype"] == torch.float32
    assert model_kwargs["device_map"] == "cpu"
    assert "torch_dtype" not in model_kwargs


def test_evovlm_counts_the_additional_image_token():
    # The repository has no processor config, so the CLS token must be declared to match the 576 image features.
    tokenizer_kwargs = LlavaLLM.get_llm_instance("SakanaAI/EvoVLM-JP-v1-7B").tokenizer_kwargs
    assert tokenizer_kwargs["num_additional_image_tokens"] == 1
