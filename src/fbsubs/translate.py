import torch
from transformers import MarianMTModel, MarianTokenizer

from .config import MARIAN_MODELS, MT_MAX_LENGTH, SUPPORTED_LANGS
from .devices import resolve_devices


class MarianTranslator:
    def __init__(self, device="auto"):
        self.device = resolve_devices(asr_device="cpu", mt_device=device).mt_device
        self.cache = {}

    def load(self, lang: str) -> None:
        if lang not in SUPPORTED_LANGS:
            raise ValueError(
                f"Unsupported language '{lang}'. Supported codes: {', '.join(SUPPORTED_LANGS)}"
            )
        if lang in self.cache:
            return
        model_name = MARIAN_MODELS[lang]
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name)
        model.eval()
        model.to(self.device)
        self.cache[lang] = (tokenizer, model)

    def translate(self, text: str, lang: str, beam_size=2) -> str:
        if lang not in SUPPORTED_LANGS:
            raise ValueError(
                f"Unsupported language '{lang}'. Supported codes: {', '.join(SUPPORTED_LANGS)}"
            )
        if not text.strip():
            return ""
        self.load(lang)
        tokenizer, model = self.cache[lang]
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MT_MAX_LENGTH,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                num_beams=beam_size,
                max_length=MT_MAX_LENGTH,
            )
        return tokenizer.decode(generated[0], skip_special_tokens=True)
