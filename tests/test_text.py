import pytest

from tts import SentenceSplitter, clean_for_speech, guess_language, split_sentences


@pytest.mark.parametrize("text, expected", [
    ("Hallo. Wie geht es dir?", ["Hallo.", "Wie geht es dir?"]),
    ("Das ist z. B. ein Test. Gut!", ["Das ist z. B. ein Test.", "Gut!"]),
    ("Das ist z.B. ein Test. Gut!", ["Das ist z.B. ein Test.", "Gut!"]),
    ("Ruf Dr. Müller an. Danke.", ["Ruf Dr. Müller an.", "Danke."]),
    ("Wir treffen uns am 3. Mai. Okay?", ["Wir treffen uns am 3. Mai.", "Okay?"]),
    ("Use e.g. Python. Or Go.", ["Use e.g. Python.", "Or Go."]),
    ("Mr. Smith is here. Hi.", ["Mr. Smith is here.", "Hi."]),
    ("It costs 3.50 euros. Cheap.", ["It costs 3.50 euros.", "Cheap."]),
    ("Wait... what? Really!", ["Wait...", "what?", "Really!"]),
    ("Line one\nLine two", ["Line one", "Line two"]),
    ("He said \"hi.\" Then left.", ["He said \"hi.\"", "Then left."]),
    ("It was founded in 2025. Then it grew.",
     ["It was founded in 2025.", "Then it grew."]),
])
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected


def test_streaming_matches_whole_text():
    text = "Das ist z. B. ein Test. Ruf Dr. Müller an! Am 3. Mai? Ja.\nEnde"
    splitter = SentenceSplitter()
    streamed = []
    for i in range(0, len(text), 3):           # arrive in small pieces
        streamed += splitter.feed(text[i:i + 3])
    streamed += splitter.flush()
    assert streamed == split_sentences(text)


def test_sentence_held_back_until_complete():
    splitter = SentenceSplitter()
    assert splitter.feed("Hello there") == []
    assert splitter.feed(". How") == ["Hello there."]
    assert splitter.flush() == ["How"]


def test_clean_for_speech_strips_markdown():
    text = "## Title\n- **bold** and *italic* with `code` and [a link](http://x.y)"
    assert clean_for_speech(text) == "Title\nbold and italic with code and a link"


@pytest.mark.parametrize("text, lang", [
    ("Ich weiß nicht, wie das geht.", "de"),
    ("Das ist eine gute Idee und sehr schön.", "de"),
    ("I don't know how this works.", "en"),
])
def test_guess_language(text, lang):
    assert guess_language(text) == lang
