"""Detección de idioma al arrancar y a petición (fase 2.14)."""

from __future__ import annotations

import queue
from types import SimpleNamespace

import numpy as np
import pytest

from src.asr import pipeline as pipeline_module
from src.asr.language_detect import MAX_WAIT_SEC, judge_language
from src.asr.pipeline import AsrPipeline
from src.asr.translate import NullTranslator
from src.audio.capture import AudioRingBuffer
from src.config import (
    add_translation_user_preset,
    apply_app_preset,
    apply_language_preset,
    load_config,
    reload_app_preset,
    save_app_preset_as,
    save_config,
    save_latency_preset_as,
    validate_config,
)
from src.preset_state import DOMAIN_APP, is_modified

RATE = 16000


# --- Decisión ---------------------------------------------------------------


def test_clear_language_is_accepted_at_once() -> None:
    verdict = judge_language({"fr": 0.95, "en": 0.03}, ["en", "fr"], last_try=False)
    assert (verdict.done, verdict.language) == (True, "fr")


def test_doubtful_language_asks_for_more_speech_then_settles() -> None:
    probs = {"pt": 0.6, "es": 0.4}
    assert not judge_language(probs, ["pt", "es"], last_try=False).done
    assert judge_language(probs, ["pt", "es"], last_try=True).language == "pt"


def test_similar_language_the_user_does_not_use_is_ignored() -> None:
    probs = {"gl": 0.45, "pt": 0.5, "es": 0.05}
    assert judge_language(probs, ["pt", "es"], last_try=False).language == "pt"


@pytest.mark.parametrize("candidates", [["en", "fr"], []])
def test_language_outside_candidates_is_not_forced(candidates: list[str]) -> None:
    probs = {"zh": 0.97, "en": 0.02, "fr": 0.001}
    verdict = judge_language(probs, candidates, last_try=True)
    assert verdict.done and verdict.language is None


# --- Preset de cada idioma --------------------------------------------------


def test_factory_preset_when_language_was_never_used() -> None:
    cfg = apply_language_preset(validate_config({"language": "en"}), "fr")
    assert (cfg["language"], cfg["app_preset"]) == ("fr", "video-fr-es")


def test_last_used_preset_wins_and_survives_disk(tmp_path) -> None:
    cfg = apply_app_preset(validate_config({}), "video-it-es")
    cfg = save_app_preset_as(cfg, "mi italiano", {**cfg, "model": "small"})
    own = cfg["app_preset"]
    cfg = apply_app_preset(cfg, "video-en-es")
    path = tmp_path / "config.json"
    save_config(cfg, path)

    cfg = apply_language_preset(load_config(path), "it")
    assert (cfg["app_preset"], cfg["model"]) == (own, "small")


def test_deleted_preset_falls_back_to_factory() -> None:
    cfg = validate_config({"language_presets": {"it": "ya-no-existe"}})
    assert cfg["language_presets"].get("it") is None
    assert apply_language_preset(cfg, "it")["app_preset"] == "video-it-es"


def test_detection_keeps_monitor_window_and_look() -> None:
    cfg = apply_app_preset(validate_config({}), "video-it-es")
    look = {"audio_monitor": "otro.monitor", "font_size": 60, "window_width": 1500}
    cfg = save_app_preset_as(cfg, "mi italiano", {**cfg, **look})
    cfg = apply_app_preset(cfg, "video-en-es")
    mine = {"audio_monitor": "mio.monitor", "font_size": 20, "window_width": 700}
    cfg = apply_language_preset({**cfg, **mine}, "it")
    assert cfg["language"] == "it"
    assert {key: cfg[key] for key in mine} == mine


def test_same_language_touches_nothing() -> None:
    cfg = validate_config({"language": "fr", "app_preset": None, "model": "medium"})
    assert apply_language_preset(cfg, "fr") == cfg


def test_same_language_with_preset_of_another_is_fixed() -> None:
    cfg = {**apply_app_preset(validate_config({}), "video-ru-es"), "language": "es"}
    assert apply_language_preset(cfg, "es")["app_preset"] == "video-es"


def test_cpu_machine_is_not_moved_to_cuda() -> None:
    mine = {"device": "cpu", "compute_type": "int8", "model": "small"}
    cfg = apply_language_preset(validate_config({**mine, "app_preset": None}), "fr")
    assert cfg["language"] == "fr"
    assert {key: cfg[key] for key in mine} == mine


def test_own_preset_brings_the_profiles_it_points_to() -> None:
    cfg = save_app_preset_as(apply_app_preset(validate_config({}), "video-en-es"), "en-mio")
    cfg = apply_app_preset(cfg, "video-it-es")
    cfg = save_latency_preset_as(cfg, "mi-lat", {"beam_size": 3})
    cfg = add_translation_user_preset(cfg, "mi-tx", {"beam_size": 5})
    cfg = save_app_preset_as(cfg, "it-mio")
    cfg = apply_app_preset(cfg, "en-mio")
    assert "mi-lat" not in cfg["latency_profiles"]

    cfg = apply_language_preset(cfg, "it")
    assert cfg["latency_mode"] == "mi-lat"
    assert cfg["latency_profiles"]["mi-lat"]["beam_size"] == 3
    assert cfg["translation_decode_preset"] == "mi-tx"
    assert cfg["translation_profiles"]["mi-tx"]["beam_size"] == 5


def _is_modified(cfg: dict) -> bool:
    return is_modified(DOMAIN_APP, cfg, cfg["app_preset"], cfg)


def test_loading_by_detection_is_not_a_user_change(tmp_path) -> None:
    look = {"second_line_mode": "original", "captions_show_partials": True}
    cfg = {**apply_app_preset(validate_config({}), "video-en-es"), **look}
    cfg = apply_language_preset(cfg, "fr")
    save_config(cfg, tmp_path / "c.json")
    cfg = load_config(tmp_path / "c.json")
    assert not _is_modified(cfg)

    changed = {**cfg, "model": "small"}
    assert _is_modified(changed)
    restored = reload_app_preset(changed)
    assert restored["model"] == "large-v3-turbo"
    assert {key: restored[key] for key in look} == look

    # Elegirlo a mano sí lo carga entero.
    assert apply_app_preset(cfg, "video-fr-es")["second_line_mode"] == "none"


# --- Pipeline ---------------------------------------------------------------


class FakeEngine:
    language = "en"
    beam_size = 1

    def __init__(self, probs: dict[str, float]) -> None:
        self.probs = probs
        self.calls = 0

    def speech_only(self, audio: np.ndarray) -> np.ndarray:
        return audio[audio != 0]

    def language_probs(self, speech: np.ndarray) -> dict[str, float]:
        self.calls += 1
        return self.probs


def _detecting(probs: dict[str, float]) -> tuple[AsrPipeline, AudioRingBuffer]:
    pipeline = AsrPipeline(
        validate_config({"language": "en"}), queue.Queue(), translator=NullTranslator()
    )
    buffer = AudioRingBuffer(max_seconds=20)
    pipeline._capture = SimpleNamespace(buffer=buffer)  # type: ignore[assignment]
    pipeline._engine = FakeEngine(probs)  # type: ignore[assignment]
    pipeline.request_language_detection()
    return pipeline, buffer


def _results(pipeline: AsrPipeline) -> list[str | None]:
    return [
        item.detected_language
        for item in list(pipeline.out_queue.queue)
        if item.detection_id is not None
    ]


def test_audio_before_the_request_is_not_used() -> None:
    pipeline, buffer = _detecting({"fr": 1.0})
    buffer.write(np.ones(5 * RATE))
    pipeline._detect_language_step()
    assert buffer.duration_seconds() == 0
    assert pipeline._engine.calls == 0


def test_open_phrase_is_closed_before_detecting() -> None:
    pipeline, _ = _detecting({"fr": 1.0})
    pipeline._last_committed = "Frase a medias"
    pipeline._detect_language_step()
    closed = pipeline.out_queue.get_nowait()
    assert closed.reset_display and closed.text == "Frase a medias"


def test_reports_once_and_keeps_audio_to_transcribe() -> None:
    pipeline, buffer = _detecting({"fr": 1.0})
    pipeline._detect_language_step()
    buffer.write(np.ones(3 * RATE))
    pipeline._detect_language_step()
    pipeline._detect_language_step()
    assert _results(pipeline) == ["fr"]
    assert buffer.duration_seconds() == 3


def test_silence_waits_without_giving_up() -> None:
    pipeline, buffer = _detecting({"fr": 1.0})
    pipeline._detect_language_step()
    for _ in range(10):
        buffer.write(np.zeros(5 * RATE))
        pipeline._detect_language_step()
    assert _results(pipeline) == []
    assert pipeline._engine.calls == 0


def test_doubt_does_not_repeat_inference_without_new_speech() -> None:
    pipeline, buffer = _detecting({"en": 0.5, "fr": 0.5})
    pipeline._detect_language_step()
    buffer.write(np.ones(2 * RATE))
    for _ in range(5):
        pipeline._detect_language_step()
    assert pipeline._engine.calls == 1


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [100.0]
    monkeypatch.setattr(
        pipeline_module, "time", SimpleNamespace(monotonic=lambda: now[0])
    )
    return now


def test_doubt_ends_by_time_if_nobody_keeps_talking(clock: list[float]) -> None:
    pipeline, buffer = _detecting({"zh": 1.0})
    pipeline._detect_language_step()
    buffer.write(np.ones(2 * RATE))
    pipeline._detect_language_step()
    assert _results(pipeline) == []
    clock[0] += MAX_WAIT_SEC
    pipeline._detect_language_step()
    assert _results(pipeline) == [None]


def test_single_word_never_decides_and_does_not_rush_later_speech(
    clock: list[float],
) -> None:
    pipeline, buffer = _detecting({"fr": 0.55, "en": 0.45})
    pipeline._detect_language_step()
    buffer.write(np.ones(RATE // 2))
    for _ in range(19):
        clock[0] += 1
        buffer.write(np.zeros(RATE))
        pipeline._detect_language_step()
    assert _results(pipeline) == [] and pipeline._engine.calls == 0

    # Empieza el vídeo: con 2 s dudosos aún se pide más voz.
    buffer.write(np.ones(2 * RATE))
    pipeline._detect_language_step()
    assert _results(pipeline) == [] and pipeline._engine.calls == 1


def test_result_of_cancelled_or_replaced_request_is_stale() -> None:
    pipeline, buffer = _detecting({"fr": 1.0})
    pipeline._detect_language_step()
    buffer.write(np.ones(3 * RATE))
    pipeline._detect_language_step()
    result = pipeline.out_queue.get_nowait()
    assert pipeline.awaits_detection(result.detection_id)
    pipeline.end_language_detection()
    assert not pipeline.awaits_detection(result.detection_id)
    pipeline.request_language_detection()
    assert not pipeline.awaits_detection(result.detection_id)


def test_failure_reports_unknown_instead_of_hanging() -> None:
    pipeline, buffer = _detecting({})
    pipeline._detect_language_step()
    pipeline._engine.language_probs = None  # type: ignore[union-attr]
    buffer.write(np.ones(3 * RATE))
    pipeline._detect_language_step()
    assert _results(pipeline) == [None]


def test_apply_language_changes_engine_without_reloading() -> None:
    pipeline, _ = _detecting({"fr": 1.0})
    engine = pipeline._engine
    pipeline.apply_language(apply_language_preset(pipeline.config, "fr"))
    assert pipeline._engine is engine and engine.language == "fr"
