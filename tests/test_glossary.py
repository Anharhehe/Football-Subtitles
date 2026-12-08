from fbsubs.glossary import Glossary


def test_protect_restore_and_longest_phrase():
    glossary = Glossary.load()
    protected = glossary.protect("Golazo y fuera de juego", "es")
    assert protected.text == "ZZ1ZZ y ZZ2ZZ"
    assert protected.mapping == {
        "ZZ1ZZ": "a stunning goal",
        "ZZ2ZZ": "offside",
    }
    restored, found = glossary.restore(protected.text, protected)
    assert restored == "A stunning goal y offside"
    assert found


def test_missing_placeholder_and_elongated_form():
    glossary = Glossary.load()
    protected = glossary.protect("goooool", "es")
    assert protected.mapping
    assert glossary.restore("goal", protected)[1] is False


def test_no_glossary_hits_leave_text_unchanged():
    glossary = Glossary.load()
    protected = glossary.protect("el equipo llega al estadio", "es")
    assert protected.text == "el equipo llega al estadio"
    assert not protected.mapping
