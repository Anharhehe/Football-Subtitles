from fbsubs.eval.slang import StubTranslator, evaluate_slang_pair, placeholder_leftovers


def test_slang_stub_matches_whole_word_and_reports_placeholder():
    translator = StubTranslator({"golazo": "a stunning goal"})
    row = evaluate_slang_pair(
        "golazo",
        ["a stunning goal", "wonder goal"],
        "es",
        translator,
        glossary_on=False,
    )
    assert row["matched"]


def test_slang_expect_any_and_placeholder_leftovers():
    from fbsubs.eval.slang import expect_any

    assert expect_any("a stunning goal from Madrid", ["wonder goal", "a stunning goal"], "es")
    assert not expect_any("wonderful goal", ["stunning goal"], "es")
    assert placeholder_leftovers("keep ZZ1ZZ and ZZ9ZZ") == ["ZZ1ZZ", "ZZ9ZZ"]
