from ubasearch.snippet import make_snippet
from ubasearch.textproc import TextProcessor

PROCESSOR = TextProcessor(stem=True, remove_stopwords=False)
MARK = ("<", ">")


def words_of(snippet: str) -> list[str]:
    return [w for w in snippet.split() if w != "..."]


def test_matching_word_is_highlighted_after_stemming():
    terms = PROCESSOR.process("aerodynamics")
    snippet = make_snippet("the aerodynamic flow over a wing", terms, PROCESSOR, mark=MARK)
    assert "<aerodynamic>" in snippet
    assert "<wing>" not in snippet


def test_snippet_is_centred_on_the_first_match_and_limited_in_length():
    text = " ".join(f"word{i}" for i in range(100)) + " slipstream " + "tail " * 50
    terms = PROCESSOR.process("slipstream")
    snippet = make_snippet(text, terms, PROCESSOR, width=25, mark=MARK)
    assert "<slipstream>" in snippet
    assert len(words_of(snippet)) <= 25
    assert snippet.startswith("... ") and snippet.endswith(" ...")


def test_no_match_gives_the_first_words_without_marks():
    text = " ".join(f"w{i}" for i in range(60))
    snippet = make_snippet(text, ["zzz"], PROCESSOR, width=25, mark=MARK)
    assert words_of(snippet) == [f"w{i}" for i in range(25)]
    assert "<" not in snippet and not snippet.startswith("...")


def test_short_text_is_returned_whole():
    assert make_snippet("a short abstract", ["zzz"], PROCESSOR, mark=MARK) == "a short abstract"


def test_empty_text():
    assert make_snippet("", ["x"], PROCESSOR) == ""