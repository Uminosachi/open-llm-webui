import pysbd
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

seg_en = pysbd.Segmenter(language="en", clean=False)
seg_ja = pysbd.Segmenter(language="ja", clean=False)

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
