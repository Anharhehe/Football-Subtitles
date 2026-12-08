import argparse
import json
import re
from pathlib import Path

from fbsubs.config import SUPPORTED_LANGS
from fbsubs.correct import Corrector, load_stopwords
from fbsubs.glossary import Glossary
from fbsubs.match_setup import load_match
from fbsubs.textnorm import key


def _read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _contains_name(text, name):
    normalized_text = key(text)
    normalized_name = key(name)
    return bool(
        normalized_name
        and re.search(
            r"(?<!\w)" + re.escape(normalized_name) + r"(?!\w)",
            normalized_text,
            re.UNICODE,
        )
    )


def evaluate(tests=None, match_path=None, run_all=False):
    if not match_path:
        raise ValueError("A match file is required")
    setup = load_match(match_path)
    tests_path = Path(tests) if tests else Path("data/name_tests")
    if run_all:
        test_directory = tests_path if tests_path.is_dir() else tests_path.parent
        test_files = sorted(test_directory.glob("names_*.jsonl"))
    else:
        test_files = [tests_path]
    glossary = Glossary.load()
    all_results = []

    for test_file in test_files:
        lang = test_file.stem.removeprefix("names_") if test_file.name.startswith("names_") else None
        if not lang or lang not in SUPPORTED_LANGS:
            samples = _read_jsonl(test_file)
            lang = samples[0]["lang"] if samples else ""
        if lang not in SUPPORTED_LANGS:
            raise ValueError(f"Cannot determine supported language for {test_file}")

        corrector = Corrector(
            setup,
            {lang: load_stopwords(lang)},
            {lang: glossary.terms(lang)},
        )
        samples = _read_jsonl(test_file)
        expected_total = expected_before = expected_after = 0
        remaining_wrong = []
        for sample in samples:
            expected_names = sample.get("expected_names", [])
            expected_total += len(expected_names)
            before_count = sum(_contains_name(sample["raw"], name) for name in expected_names)
            corrected = corrector.correct(sample["raw"], lang).text
            after_count = sum(_contains_name(corrected, name) for name in expected_names)
            expected_before += before_count
            expected_after += after_count
            missing = [
                name for name in expected_names
                if not _contains_name(corrected, name)
            ]
            if missing:
                remaining_wrong.append({"id": sample.get("id"), "names": missing})

        clean_path = test_file.with_name(f"clean_{lang}.jsonl")
        false_positive_sentences = 0
        wrongly_changed_words = 0
        if clean_path.exists():
            for sample in _read_jsonl(clean_path):
                result = corrector.correct(sample["raw"], lang)
                if result.matches:
                    false_positive_sentences += 1
                    wrongly_changed_words += sum(
                        len(match.original.split()) for match in result.matches
                    )

        result = {
            "lang": lang,
            "name_accuracy_before": expected_before / expected_total if expected_total else 0.0,
            "name_accuracy_after": expected_after / expected_total if expected_total else 0.0,
            "correct_names_before": expected_before,
            "correct_names_after": expected_after,
            "expected_names": expected_total,
            "false_positives": false_positive_sentences,
            "wrongly_changed_words": wrongly_changed_words,
            "remaining_wrong": remaining_wrong,
        }
        all_results.append(result)
        output = Path("outputs") / f"name_eval_{lang}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("lang  before  after  false-positive sentences  changed words")
    for result in all_results:
        print(
            f"{result['lang']:<5} "
            f"{result['name_accuracy_before']:.1%}   "
            f"{result['name_accuracy_after']:.1%}   "
            f"{result['false_positives']:>5}                       "
            f"{result['wrongly_changed_words']:>5}"
        )
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests")
    parser.add_argument("--match", required=True)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    return evaluate(args.tests, args.match, run_all=args.all)


if __name__ == "__main__":
    raise SystemExit(main())
