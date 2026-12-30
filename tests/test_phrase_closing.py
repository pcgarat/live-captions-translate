"""Cierre de frases: orden de traducciones, silencios y texto que solo se alarga."""

from __future__ import annotations

import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from src.asr import pipeline as pipeline_module
from src.asr.phrases import STALL_SEC, split_sentences
from src.asr.pipeline import AsrPipeline
from src.asr.translate import NullTranslator
from src.audio.capture import AudioRingBuffer
from src.config import validate_config


@pytest.mark.parametrize(
    "text",
    [
        "How are you? Fine thanks",
        "كيف حالك اليوم؟ أنا بخير شكرا",
        "मैं ठीक हूँ। आप कैसे हैं",
        "元気ですか？はい元気です",
        "Как дела? Хорошо",
        "잘 지내요? 네 좋아요",
    ],
)
def test_question_or_stop_closes_sentence_in_every_script(text: str) -> None:
    assert len(split_sentences(text)) == 2


def test_new_phrase_translation_waits_for_previous_close() -> None:
    """Si se adelanta, el cierre borra de pantalla la traducción nueva."""
    started, release = threading.Event(), threading.Event()

    class Blocking:
        def translate(self, text, source_lang, target_lang="es", decode=None) -> str:
            started.set()
            release.wait(timeout=2.0)
            return f"ES:{text}"

    q: queue.Queue = queue.Queue()
    cfg = validate_config({"translation_enabled": True, "language": "en"})
    pipeline = AsrPipeline(cfg, q, translator=Blocking())
    pipeline._emit_committed("Old phrase", language="en", now=1.0)
    assert started.wait(timeout=2.0)
    pipeline._close_phrase("Old phrase done.", language="en")
    pipeline._emit_committed("New phrase", language="en", now=2.0)
    release.set()
    pipeline.flush_translations()
    pipeline.stop()

    translated = [i.translated_text for i in list(q.queue) if i.translated_text]
    assert translated == ["ES:Old phrase", "ES:Old phrase done.", "ES:New phrase"]


def _pipeline_with_audio(seconds: int) -> tuple[AsrPipeline, np.ndarray]:
    pipeline = AsrPipeline(
        validate_config({}), queue.Queue(), translator=NullTranslator()
    )
    buffer = AudioRingBuffer()
    audio = np.zeros(seconds * buffer.sample_rate, dtype=np.float32)
    buffer.write(audio)
    pipeline._capture = SimpleNamespace(buffer=buffer)  # type: ignore[assignment]
    return pipeline, audio


def test_single_empty_hypothesis_keeps_audio_of_open_phrase(monkeypatch) -> None:
    now = [100.0]
    monkeypatch.setattr(
        pipeline_module, "time", SimpleNamespace(monotonic=lambda: now[0])
    )
    pipeline, audio = _pipeline_with_audio(10)
    pipeline._last_committed = "Half a phrase"

    pipeline._handle_empty_hypothesis(audio, language="es")
    assert pipeline._capture.buffer.duration_seconds() == 10.0
    assert pipeline.out_queue.empty()

    # Si el vacío dura, la frase se cierra con lo último reconocido.
    now[0] += STALL_SEC
    pipeline._handle_empty_hypothesis(audio, language="es")
    closed = pipeline.out_queue.get_nowait()
    assert closed.reset_display and closed.text == "Half a phrase"
    assert pipeline._capture.buffer.duration_seconds() == 1.0
    assert pipeline._last_committed == ""


def test_silence_without_open_phrase_is_discarded_at_once() -> None:
    pipeline, audio = _pipeline_with_audio(10)
    pipeline._handle_empty_hypothesis(audio, language="es")
    assert pipeline._capture.buffer.duration_seconds() == 1.0
    assert pipeline.out_queue.empty()
