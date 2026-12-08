import argparse

from faster_whisper import WhisperModel
from transformers import MarianMTModel, MarianTokenizer

from fbsubs.config import MARIAN_MODELS


def download_models(whisper_model="small"):
    WhisperModel(whisper_model)
    print(f"done: Whisper {whisper_model}")

    for lang, model_name in MARIAN_MODELS.items():
        MarianTokenizer.from_pretrained(model_name)
        MarianMTModel.from_pretrained(model_name)
        print(f"done: Marian {lang}")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--whisper-model", default="small")
    args = parser.parse_args()
    return download_models(args.whisper_model)


if __name__ == "__main__":
    raise SystemExit(main())
