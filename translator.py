import pysbd
import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from custom_logging import ollm_logging

MAX_INPUT_TOKENS = 1500
MAX_NEW_TOKENS = 2048
MIN_FREE_VRAM_BYTES = 5 * 1024 ** 3

seg_en = pysbd.Segmenter(language="en", clean=False)
seg_ja = pysbd.Segmenter(language="ja", clean=False)


def _split_blocks(text):
    """Split text at blank lines, keeping each fenced code block in one piece."""
    blocks = []
    lines = []
    in_code = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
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


def make_translator(model_id, **tokenizer_options):
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_options)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    options = {}
    if "tgt_lang" in tokenizer_options:
        options["forced_bos_token_id"] = tokenizer.convert_tokens_to_ids(tokenizer_options["tgt_lang"])

    def translate_segment(segment):
        inputs = tokenizer(segment, return_tensors="pt")
        output = model.generate(**inputs, **options)
        return tokenizer.decode(output[0], skip_special_tokens=True).strip()

    return translate_segment


translator_en_ja = None
translator_ja_en = None


def load_translator():
    global translator_en_ja, translator_ja_en
    if translator_ja_en is None:
        translator_ja_en = make_translator("Helsinki-NLP/opus-mt-ja-en")
    if translator_en_ja is None:
        translator_en_ja = make_translator("facebook/mbart-large-50-one-to-many-mmt",
                                           src_lang="en_XX", tgt_lang="ja_XX")


def translate(text, src_lang, tgt_lang):
    load_translator()

    if src_lang == "en" and tgt_lang == "ja":
        seg_text = seg_en.segment(text)
        translated_text = []
        for seg in tqdm(seg_text):
            translated_text.append(translator_en_ja(seg))
        return "".join(translated_text)
    elif src_lang == "ja" and tgt_lang == "en":
        seg_text = seg_ja.segment(text)
        translated_text = []
        for seg in tqdm(seg_text):
            translated_text.append(translator_ja_en(seg))
        return "".join(translated_text)
    else:
        raise NotImplementedError
