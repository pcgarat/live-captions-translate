from __future__ import annotations

import pytest

from src.asr.phrases import Word, cut_time, find_cut, join_words, split_sentences


def _words(*items: tuple[str, float, float]) -> list[Word]:
    return [Word(text=t, start=a, end=b) for t, a, b in items]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One. Two three", ["One.", "Two three"]),
        ("The U.N. Council met. Then left", ["The U.N. Council met.", "Then left"]),
        ("Ask Dr. Smith now", ["Ask Dr. Smith now"]),
        ("wait... what", ["wait... what"]),
        ("こんにちは。元気ですか。", ["こんにちは。", "元気ですか。"]),
        ("", []),
    ],
)
def test_split_sentences(text: str, expected: list[str]) -> None:
    assert split_sentences(text) == expected


def test_cut_at_last_sentence_with_audio_behind() -> None:
    words = _words((" Hi.", 0, 1), (" It", 1.4, 2), (" works.", 2, 3), (" So", 3.2, 6))
    assert find_cut(words, 6.0) == 3
    assert cut_time(words, 3, 6.0) == pytest.approx(3.1)


def test_no_cut_when_the_full_stop_is_at_the_edge() -> None:
    """Whisper pone punto a cualquier audio truncado: el del borde no cuenta."""
    words = _words((" It", 0, 1), (" works.", 1, 5.5), (" So", 5.6, 5.9))
    assert find_cut(words, 6.0) == 0


def test_forced_cut_uses_longest_pause_of_second_half() -> None:
    words = _words((" a", 0, 1), (" b", 4, 8), (" c", 8.1, 10), (" d", 11, 13), (" e", 13, 15))
    assert find_cut(words, 15.0) == 0
    assert find_cut(words, 15.0, force=True) == 3


def test_cut_time_after_last_word_stays_inside_audio() -> None:
    words = _words((" a", 0, 1))
    assert cut_time(words, 1, 5.0) == pytest.approx(1.2)
    assert cut_time(words, 1, 1.1) == pytest.approx(1.1)


def test_join_words_keeps_japanese_unspaced() -> None:
    assert join_words(_words(("元気", 0, 1), ("です", 1, 2))) == "元気です"
    assert join_words(_words((" I", 0, 1), (" am", 1, 2))) == "I am"
