from fbsubs.eval.arabic import (
    compare_models,
    load_dialect_pairs,
    model_comparison,
    summarize_normalized_errors,
)


def test_dialect_csv_uses_specified_column_names(tmp_path):
    pairs = tmp_path / "pairs.csv"
    pairs.write_text(
        "dialect_form,msa_form,dialect\n"
        "كورة,كرة,egyptian\n",
        encoding="utf-8",
    )

    assert load_dialect_pairs(pairs) == [{
        "dialect": "egyptian",
        "source": "كورة",
        "target": "كرة",
    }]


def test_arabic_error_summary_and_model_comparison_are_callable():
    summary = summarize_normalized_errors([{
        "dialect": "egyptian",
        "target": "هدف جميل",
        "hypothesis": "هدف رائع",
    }])
    assert summary["total"] == 1
    assert summary["by_dialect"]["egyptian"]["ref_words"] == 2

    class FakeModel:
        def translate(self, text, lang):
            assert lang == "ar"
            return text

    factories = {"small-vad-on": FakeModel}
    result = compare_models([{"source": "هدف", "target": "هدف"}], factories)
    assert result["small-vad-on"]["summary"]["wer"] == 0
    assert model_comparison is compare_models
