import copy
import platform

import torch
from huggingface_hub import snapshot_download
from transformers import (AutoProcessor, BitsAndBytesConfig, Gemma3ForConditionalGeneration,
                          LlavaForConditionalGeneration, LlavaNextForConditionalGeneration,
                          LlavaNextProcessor, PaliGemmaForConditionalGeneration,
                          PaliGemmaProcessor)

from cache_manager import clear_cache_decorator
from custom_logging import ollm_logging
from registry import get_llm_class, register_model

from .base import (BaseAbstractLLM, LLMConfig, check_package_installed, compare_package_version,
                   ensure_tensor_dtype, replace_br_and_code)

if not check_package_installed("bitsandbytes"):
    raise ModuleNotFoundError("Please install the bitsandbytes package to use the load_in_4bit option.")


@register_model("llava-mistral")
class LlavaMistralModel(LLMConfig):
    include_name: str = "llava-*-mistral"

    prompt_template = "[INST] <image>\n{prompt} [/INST]"
    quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)

    def __init__(self):
        tokenizer_kwargs = {}
        if compare_package_version("transformers", "4.45.0") >= 0:
            tokenizer_kwargs.update(dict(patch_size=14, vision_feature_select_strategy="default"))

        super().__init__(
            model_class=LlavaNextForConditionalGeneration,
            tokenizer_class=LlavaNextProcessor,
            model_kwargs=dict(
                device_map="auto",
                dtype=torch.float16,
                low_cpu_mem_usage=True,
                quantization_config=self.quantization_config,
                offload_buffers=True,
            ),
            model_generate_name="generate",
            tokenizer_kwargs=tokenizer_kwargs,
            tokenizer_input_kwargs=dict(
                return_tensors="pt",
            ),
            tokenizer_decode_kwargs=dict(
                skip_special_tokens=True,
            ),
            output_text_only=True,
            multimodal_image=True,
            imagep_config=dict(prompt_is_list=True, image_is_list=False,
                               image_is_first=(compare_package_version("transformers", "4.45.0") >= 0)),
        )

    @replace_br_and_code
    @clear_cache_decorator
    def create_prompt(self, chatbot, ollm_model_id, input_text_box, rag_text_box, tokenizer=None):
        prompt = self.prompt_template.format(prompt=input_text_box)
        return prompt

    @clear_cache_decorator
    def get_generate_kwargs(self, tokenizer, inputs, ollm_model_id, generate_params):
        generate_kwargs = super().get_generate_kwargs(tokenizer, inputs, ollm_model_id, generate_params)
        return generate_kwargs

    @clear_cache_decorator
    def retreive_output_text(self, input_text, output_text, ollm_model_id, tokenizer=None):
        return output_text


@register_model("llava-vicuna")
class LlavaVicunaModel(LLMConfig):
    include_name: str = "llava-*-vicuna"

    prompt_template = ("A chat between a curious human and an artificial intelligence assistant. "
                       "The assistant gives helpful, detailed, and polite answers to the human's questions. "
                       "USER: <image>\n{prompt} ASSISTANT:")
    quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)

    def __init__(self):
        tokenizer_kwargs = {}
        if compare_package_version("transformers", "4.45.0") >= 0:
            tokenizer_kwargs.update(dict(patch_size=14, vision_feature_select_strategy="default"))

        super().__init__(
            model_class=LlavaNextForConditionalGeneration,
            tokenizer_class=LlavaNextProcessor,
            model_kwargs=dict(
                device_map="auto",
                dtype=torch.float16,
                low_cpu_mem_usage=True,
                quantization_config=self.quantization_config,
                offload_buffers=True,
            ),
            model_generate_name="generate",
            tokenizer_kwargs=tokenizer_kwargs,
            tokenizer_input_kwargs=dict(
                return_tensors="pt",
            ),
            tokenizer_decode_kwargs=dict(
                skip_special_tokens=True,
            ),
            output_text_only=True,
            multimodal_image=True,
            imagep_config=dict(prompt_is_list=True, image_is_list=False,
                               image_is_first=(compare_package_version("transformers", "4.45.0") >= 0)),
        )

    @replace_br_and_code
    @clear_cache_decorator
    def create_prompt(self, chatbot, ollm_model_id, input_text_box, rag_text_box, tokenizer=None):
        prompt = self.prompt_template.format(prompt=input_text_box)
        return prompt

    @clear_cache_decorator
    def get_generate_kwargs(self, tokenizer, inputs, ollm_model_id, generate_params):
        generate_kwargs = super().get_generate_kwargs(tokenizer, inputs, ollm_model_id, generate_params)
        return generate_kwargs

    @clear_cache_decorator
    def retreive_output_text(self, input_text, output_text, ollm_model_id, tokenizer=None):
        return output_text


@register_model("llava-llama-3")
class LlavaLlama3Model(LLMConfig):
    include_name: str = "llava-llama-3"

    prompt_template = ("<|start_header_id|>user<|end_header_id|>\n\n<image>\n{prompt}<|eot_id|>"
                       "<|start_header_id|>assistant<|end_header_id|>\n\n")
    quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    quantization_config.bnb_4bit_quant_type = "nf4"

    def __init__(self):
        tokenizer_kwargs = {}
        if compare_package_version("transformers", "4.45.0") >= 0:
            tokenizer_kwargs.update(dict(patch_size=14, vision_feature_select_strategy="default"))

        super().__init__(
            model_class=LlavaForConditionalGeneration,
            tokenizer_class=AutoProcessor,
            model_kwargs=dict(
                device_map="auto",
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                quantization_config=self.quantization_config,
                offload_buffers=True,
            ),
            model_generate_name="generate",
            tokenizer_kwargs=tokenizer_kwargs,
            tokenizer_input_kwargs=dict(
                return_tensors="pt",
            ),
            tokenizer_decode_kwargs=dict(
                skip_special_tokens=True,
            ),
            output_text_only=True,
            multimodal_image=True,
            imagep_config=dict(prompt_is_list=True, image_is_list=False,
                               image_is_first=(compare_package_version("transformers", "4.45.0") >= 0)),
        )

    @replace_br_and_code
    @clear_cache_decorator
    def create_prompt(self, chatbot, ollm_model_id, input_text_box, rag_text_box, tokenizer=None):
        prompt = self.prompt_template.format(prompt=input_text_box)
        return prompt

    @clear_cache_decorator
    def get_generate_kwargs(self, tokenizer, inputs, ollm_model_id, generate_params):
        generate_kwargs = super().get_generate_kwargs(tokenizer, inputs, ollm_model_id, generate_params)
        return generate_kwargs

    @clear_cache_decorator
    def retreive_output_text(self, input_text, output_text, ollm_model_id, tokenizer=None):
        return output_text


@register_model("llava-1.5")
class Llava15Model(LLMConfig):
    include_name: str = "llava-1.5"

    prompt_template = "USER: <image>\n{prompt}\nASSISTANT: "
    quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)

    def __init__(self):
        tokenizer_kwargs = {}
        if compare_package_version("transformers", "4.45.0") >= 0:
            tokenizer_kwargs.update(dict(patch_size=14, vision_feature_select_strategy="default"))

        super().__init__(
            model_class=LlavaForConditionalGeneration,
            tokenizer_class=AutoProcessor,
            model_kwargs=dict(
                device_map="auto",
                dtype=torch.float16,
                low_cpu_mem_usage=True,
                quantization_config=self.quantization_config,
                offload_buffers=True,
            ),
            model_generate_name="generate",
            tokenizer_kwargs=tokenizer_kwargs,
            tokenizer_input_kwargs=dict(
                return_tensors="pt",
            ),
            tokenizer_decode_kwargs=dict(
                skip_special_tokens=True,
            ),
            output_text_only=True,
            multimodal_image=True,
            imagep_config=dict(prompt_is_list=True, image_is_list=False,
                               image_is_first=(compare_package_version("transformers", "4.45.0") >= 0)),
        )

    @replace_br_and_code
    @clear_cache_decorator
    def create_prompt(self, chatbot, ollm_model_id, input_text_box, rag_text_box, tokenizer=None):
        prompt = self.prompt_template.format(prompt=input_text_box)
        return prompt

    @clear_cache_decorator
    def get_generate_kwargs(self, tokenizer, inputs, ollm_model_id, generate_params):
        generate_kwargs = super().get_generate_kwargs(tokenizer, inputs, ollm_model_id, generate_params)
        return generate_kwargs

    @clear_cache_decorator
    def retreive_output_text(self, input_text, output_text, ollm_model_id, tokenizer=None):
        return output_text


@register_model("paligemma2")
class PaliGemma2Model(LLMConfig):
    include_name: str = "/paligemma2"

    prompt_template = "<image> {prompt}"

    def __init__(self):
        tokenizer_kwargs = {}

        super().__init__(
            model_class=PaliGemmaForConditionalGeneration,
            tokenizer_class=PaliGemmaProcessor,
            model_kwargs=dict(
                device_map="auto",
                dtype=torch.bfloat16,
            ),
            model_generate_name="generate",
            tokenizer_kwargs=tokenizer_kwargs,
            tokenizer_input_kwargs=dict(
                return_tensors="pt",
            ),
            tokenizer_decode_kwargs=dict(
                skip_special_tokens=True,
            ),
            output_text_only=True,
            multimodal_image=True,
            imagep_config=dict(prompt_is_list=False, image_is_list=False,
                               image_is_first=(compare_package_version("transformers", "4.45.0") >= 0)),
        )

    @replace_br_and_code
    @clear_cache_decorator
    def create_prompt(self, chatbot, ollm_model_id, input_text_box, rag_text_box, tokenizer=None):
        prompt = self.prompt_template.format(prompt=input_text_box)
        return prompt

    @clear_cache_decorator
    def get_generate_kwargs(self, tokenizer, inputs, ollm_model_id, generate_params):
        generate_kwargs = super().get_generate_kwargs(tokenizer, inputs, ollm_model_id, generate_params)
        return generate_kwargs

    @clear_cache_decorator
    def retreive_output_text(self, input_text, output_text, ollm_model_id, tokenizer=None):
        return output_text


@register_model("gemma3")
class Gemma3Model(LLMConfig):
    include_name: str = "/gemma-3"

    def __init__(self):
        tokenizer_kwargs = {"use_fast": True}

        super().__init__(
            model_class=Gemma3ForConditionalGeneration,
            tokenizer_class=AutoProcessor,
            model_kwargs=dict(
                device_map="auto",
            ),
            model_generate_name="generate",
            tokenizer_kwargs=tokenizer_kwargs,
            tokenizer_input_kwargs=dict(
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ),
            tokenizer_decode_kwargs=dict(
                skip_special_tokens=True,
            ),
            output_text_only=True,
            multimodal_image=True,
            imagep_config=dict(prompt_is_list=False, image_is_list=False,
                               image_is_first=(compare_package_version("transformers", "4.45.0") >= 0)),
        )

    @replace_br_and_code
    @clear_cache_decorator
    def create_prompt(self, chatbot, ollm_model_id, input_text_box, rag_text_box, tokenizer=None):
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are a helpful assistant."}]
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": input_text_box},
                ]
            }
        ]
        return messages

    @clear_cache_decorator
    def get_generate_kwargs(self, tokenizer, inputs, ollm_model_id, generate_params):
        inputs.update(generate_params)
        return inputs

    @clear_cache_decorator
    def retreive_output_text(self, input_text, output_text, ollm_model_id, tokenizer=None):
        return output_text


@register_model("llava-calm2")
class LlavaCALM2Model(LLMConfig):
    include_name: str = "llava-calm2"

    prompt_template = "USER: <image>\n{prompt}\nASSISTANT: "
    torch_dtype = torch.bfloat16

    def __init__(self):
        model_kwargs = dict(
            device_map=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            dtype=self.torch_dtype,
            low_cpu_mem_usage=True,
            offload_buffers=True,
        )
        quantization_config = copy.deepcopy(self.quantization_4bit_config)
        quantization_config.llm_int8_skip_modules = ["o_proj", "lm_head", "out_proj", "head"]
        model_kwargs.update(dict(quantization_config=quantization_config))

        tokenizer_kwargs = {}
        # if compare_package_version("transformers", "4.45.0") >= 0:
        #     tokenizer_kwargs.update(dict(patch_size=14, vision_feature_select_strategy="default"))

        super().__init__(
            model_class=LlavaForConditionalGeneration,
            tokenizer_class=AutoProcessor,
            model_kwargs=model_kwargs,
            model_generate_name="generate",
            tokenizer_kwargs=tokenizer_kwargs,
            tokenizer_input_kwargs=dict(
                return_tensors="pt",
            ),
            tokenizer_decode_kwargs=dict(
                skip_special_tokens=True,
            ),
            output_text_only=True,
            multimodal_image=True,
            imagep_config=dict(prompt_is_list=True, image_is_list=False,
                               image_is_first=(compare_package_version("transformers", "4.45.0") >= 0)),
        )

    @replace_br_and_code
    @clear_cache_decorator
    def create_prompt(self, chatbot, ollm_model_id, input_text_box, rag_text_box, tokenizer=None):
        prompt = self.prompt_template.format(prompt=input_text_box)
        return prompt

    @clear_cache_decorator
    def get_generate_kwargs(self, tokenizer, inputs, ollm_model_id, generate_params):
        generate_kwargs = super().get_generate_kwargs(tokenizer, inputs, ollm_model_id, generate_params)
        if "pixel_values" in generate_kwargs:
            generate_kwargs["pixel_values"] = ensure_tensor_dtype(generate_kwargs["pixel_values"], self.torch_dtype)
        return generate_kwargs

    @clear_cache_decorator
    def retreive_output_text(self, input_text, output_text, ollm_model_id, tokenizer=None):
        return output_text


@register_model("evovlm-jp")
class EvoVLMModel(LLMConfig):
    include_name: str = "EvoVLM-JP"

    prompt_template = """<s>[INST] <image>\n{prompt} [/INST]"""
    quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)

    def __init__(self):
        tokenizer_kwargs = {}
        if compare_package_version("transformers", "4.45.0") >= 0:
            tokenizer_kwargs.update(dict(patch_size=14, vision_feature_select_strategy="default",
                                         num_additional_image_tokens=1))

        super().__init__(
            model_class=LlavaForConditionalGeneration,
            tokenizer_class=AutoProcessor,
            model_kwargs=dict(
                device_map="auto",
                dtype=torch.float16,
                low_cpu_mem_usage=True,
                quantization_config=self.quantization_config,
                offload_buffers=True,
            ),
            model_generate_name="generate",
            tokenizer_kwargs=tokenizer_kwargs,
            tokenizer_input_kwargs=dict(
                return_tensors="pt",
            ),
            tokenizer_decode_kwargs=dict(
                skip_special_tokens=True,
            ),
            output_text_only=True,
            multimodal_image=True,
            imagep_config=dict(prompt_is_list=True, image_is_list=False,
                               image_is_first=(compare_package_version("transformers", "4.45.0") >= 0)),
        )

    @replace_br_and_code
    @clear_cache_decorator
    def create_prompt(self, chatbot, ollm_model_id, input_text_box, rag_text_box, tokenizer=None):
        prompt = self.prompt_template.format(prompt=input_text_box)
        return prompt

    @clear_cache_decorator
    def get_generate_kwargs(self, tokenizer, inputs, ollm_model_id, generate_params):
        generate_kwargs = super().get_generate_kwargs(tokenizer, inputs, ollm_model_id, generate_params)
        return generate_kwargs

    @clear_cache_decorator
    def retreive_output_text(self, input_text, output_text, ollm_model_id, tokenizer=None):
        return output_text


class LlavaLLM(BaseAbstractLLM):
    @clear_cache_decorator
    @staticmethod
    def download_model(ollm_model_id, local_files_only=False):
        """Download Open LLM and Llama models.

        Args:
            ollm_model_id (str): String of Open LLM model ID.
            local_files_only (bool, optional): If True, use only local files. Defaults to False.

        Returns:
            str: string of download result.
        """
        if not local_files_only:
            ollm_logging.info(f"Downloading {ollm_model_id}")
        try:
            llm_class = get_llm_class(ollm_model_id)
            if hasattr(llm_class, "download_kwargs") and isinstance(llm_class.download_kwargs, dict):
                snapshot_download(repo_id=ollm_model_id, local_files_only=local_files_only, **llm_class.download_kwargs)
            else:
                snapshot_download(repo_id=ollm_model_id, local_files_only=local_files_only)
        except FileNotFoundError:
            return "Model not found. Please download the model first."
        except Exception as e:
            return str(e)

        return LLMConfig.DOWNLOAD_COMPLETE

    @clear_cache_decorator
    @staticmethod
    def get_llm_instance(ollm_model_id, cpu_execution_chk=False):
        """Get model and tokenizer class.

        Args:
            ollm_model_id (str): String of Open LLM model ID.
            cpu_execution_chk (bool, optional): If True, use CPU execution. Defaults to False.

        Returns:
            object: Open LLM model instance.
        """
        llm = get_llm_class(ollm_model_id)()

        llm.cpu_execution(cpu_execution_chk)

        if platform.system() == "Darwin":
            llm.model_kwargs.update(dict(dtype=torch.float32))
            if "quantization_config" in llm.model_kwargs:
                llm.model_kwargs.pop("quantization_config")

        ollm_logging.info(f"model_kwargs: {llm.model_kwargs}")

        return llm

    @clear_cache_decorator
    @staticmethod
    def get_model(ollm_model_id, model_params, generate_params):
        pmnop = "pretrained_model_name_or_path"
        if "quantize_config" in model_params.model_kwargs:
            model = model_params.model_class.from_quantized(
                ollm_model_id if pmnop not in model_params.model_kwargs else model_params.model_kwargs.pop(pmnop),
                **model_params.model_kwargs,
            )
        else:
            model = model_params.model_class.from_pretrained(
                ollm_model_id if pmnop not in model_params.model_kwargs else model_params.model_kwargs.pop(pmnop),
                **model_params.model_kwargs,
            )
        model.eval()
        model.tie_weights()

        return model

    @clear_cache_decorator
    @staticmethod
    def get_tokenizer(ollm_model_id, model_params):
        pmnop = "pretrained_model_name_or_path"
        tokenizer = model_params.tokenizer_class.from_pretrained(
            ollm_model_id if pmnop not in model_params.tokenizer_kwargs else model_params.tokenizer_kwargs.pop(pmnop),
            **model_params.tokenizer_kwargs,
        )

        return tokenizer


def get_llava_ollm_model_ids():
    """Get list of model IDs for the LLaVA models.

    Returns:
        list: List of model IDs for the LLaVA models.
    """
    llava_ollm_model_ids = [
        "google/gemma-3-4b-it",
        "google/paligemma2-3b-pt-224",
        "google/paligemma2-3b-pt-448",
        "llava-hf/llava-v1.6-mistral-7b-hf",
        "llava-hf/llava-v1.6-vicuna-7b-hf",
        "llava-hf/llava-1.5-7b-hf",
        "SakanaAI/EvoVLM-JP-v1-7B",
    ]

    return llava_ollm_model_ids
