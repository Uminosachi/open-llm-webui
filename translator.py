import threading

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from custom_logging import ollm_logging

MODEL_ID = "google/translategemma-4b-it"
MAX_INPUT_TOKENS = 1500
MAX_NEW_TOKENS = 2048
MIN_FREE_VRAM_BYTES = 5 * 1024 ** 3

_processor = None
_model = None
_load_lock = threading.Lock()


def _split_blocks(text):
    """Split text at blank lines, keeping each fenced code block in one piece."""
    blocks = []
    lines = []
    in_code = False
    for line in text.splitlines():
        fence = line.lstrip()
        # A line such as ```code``` opens and closes on its own, so it does not start a block.
        if fence.startswith("```") and (in_code or "```" not in fence[3:]):
            in_code = not in_code
        if line.strip() or in_code:
            lines.append(line)
        elif lines:
            blocks.append("\n".join(lines))
            lines = []
    if lines:
        blocks.append("\n".join(lines))
    return blocks


def split_text(text, count_tokens, limit=MAX_INPUT_TOKENS):
    """Split long text into chunks of whole paragraphs.

    Args:
        text (str): Text to split.
        count_tokens (Callable[[str], int]): Function that returns the token count of a string.
        limit (int, optional): Maximum tokens per chunk. A single paragraph or code block over the limit is kept whole.

    Returns:
        list[str]: Chunks in their original order.
    """
    if count_tokens(text) <= limit:
        return [text]

    chunks = []
    for block in _split_blocks(text):
        if chunks and count_tokens(f"{chunks[-1]}\n\n{block}") <= limit:
            chunks[-1] = f"{chunks[-1]}\n\n{block}"
        else:
            chunks.append(block)
    return chunks


def select_device():
    """Select where to load the translation model.

    Returns:
        str: "cuda" if enough VRAM is free, otherwise "cpu".
    """
    if not torch.cuda.is_available():
        return "cpu"
    free_bytes, _ = torch.cuda.mem_get_info(0)
    if free_bytes >= MIN_FREE_VRAM_BYTES:
        return "cuda"
    ollm_logging.warning(f"Only {free_bytes / 1024 ** 3:.1f} GiB of VRAM is free. Translation will run on the CPU and be slow.")
    return "cpu"


def load_translator():
    """Load the translation model once and share it between both directions."""
    global _processor, _model
    with _load_lock:
        if _model is not None:
            return

        device = select_device()
        ollm_logging.info(f"Loading {MODEL_ID} on {device}")
        model_kwargs = dict(device_map="cpu", dtype=torch.bfloat16)
        if device == "cuda":
            model_kwargs.update(dict(
                device_map={"": 0},
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                ),
            ))
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **model_kwargs)
        model.eval()
        _processor, _model = processor, model


def _count_tokens(text):
    return len(_processor.tokenizer(text, add_special_tokens=False)["input_ids"])


def _translate_chunk(text, src_lang, tgt_lang):
    messages = [{
        "role": "user",
        "content": [{
            "type": "text",
            "source_lang_code": src_lang,
            "target_lang_code": tgt_lang,
            "text": text,
        }],
    }]
    inputs = _processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(_model.device)

    # The model's generation config has no EOS token, so generation would not stop without these.
    tokenizer = _processor.tokenizer
    eos_token_ids = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")]
    with torch.inference_mode():
        outputs = _model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            disable_compile=True,
            eos_token_id=eos_token_ids,
        )
    output_ids = outputs[0][inputs["input_ids"].shape[1]:]
    if len(output_ids) >= MAX_NEW_TOKENS and output_ids[-1].item() not in eos_token_ids:
        ollm_logging.warning(f"Translation reached {MAX_NEW_TOKENS} tokens and may be cut off.")
    return _processor.decode(output_ids, skip_special_tokens=True).strip()


def translate(text, src_lang, tgt_lang):
    """Translate text between English and Japanese.

    Args:
        text (str): Text to translate.
        src_lang (str): Source language, "en" or "ja".
        tgt_lang (str): Target language, "ja" or "en".

    Returns:
        str: Translated text. Blank text is returned unchanged.
    """
    if (src_lang, tgt_lang) not in (("en", "ja"), ("ja", "en")):
        raise NotImplementedError(f"Unsupported translation: {src_lang} -> {tgt_lang}")
    if not text.strip():
        return text

    load_translator()
    chunks = split_text(text, _count_tokens)
    return "\n\n".join(_translate_chunk(chunk, src_lang, tgt_lang) for chunk in chunks)
