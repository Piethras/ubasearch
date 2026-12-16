from ubasearch.textproc import TextProcessor


def test_tokenize_lowercases_and_splits():
    assert TextProcessor.tokenize("Mach-2 Flow, past!") == ["mach", "2", "flow", "past"]


def test_stopwords_removed_without_stemming():
    tp = TextProcessor(stem=False)
    assert tp.process("the boundary layer in simple shear flow") == [
        "boundary", "layer", "simple", "shear", "flow",
    ]


def test_stemming():
    tp = TextProcessor(stem=True)
    assert tp.process("running flows") == ["run", "flow"]


def test_no_stopword_removal():
    tp = TextProcessor(stem=False, remove_stopwords=False)
    assert "the" in tp.process("the wing")