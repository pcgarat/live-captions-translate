"""Qué hace la app con el resultado de la detección (fase 2.14)."""

from __future__ import annotations

import os
import queue

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6 import QtWidgets

from src import app as app_module
from src.app import AppController
from src.asr.types import CaptionUpdate
from src.config import validate_config
from src.ui.overlay import SubtitleOverlay


class FakePipeline:
    created: list[FakePipeline] = []

    def __init__(self, config, out_queue, tracer=None) -> None:
        self.config = config
        self.running = False
        self.detecting_language = False
        self.request_id = 0
        self.swapped_to: str | None = None
        FakePipeline.created.append(self)

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def request_language_detection(self) -> None:
        self.request_id += 1
        self.detecting_language = True

    def awaits_detection(self, detection_id) -> bool:
        return self.detecting_language and detection_id == self.request_id

    def end_language_detection(self) -> None:
        self.detecting_language = False

    def apply_language(self, config) -> None:
        self.swapped_to = config["language"]

    def apply_latency_settings(self, config) -> None: ...

    def apply_translation_settings(self, config) -> None: ...


@pytest.fixture
def ctl(tmp_path, monkeypatch: pytest.MonkeyPatch):
    qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    FakePipeline.created = []
    monkeypatch.setattr(app_module, "AsrPipeline", FakePipeline)
    monkeypatch.setattr(app_module, "list_audio_sources", lambda: [])
    monkeypatch.setattr(
        app_module, "resolve_config_path", lambda: tmp_path / "config.json"
    )
    controller = AppController()
    controller.config = validate_config(
        {"app_preset": "video-en-es", "model": "large-v3-turbo",
         "compute_type": "int8_float16", "audio_monitor": "a.monitor"}
    )
    controller.queue = queue.Queue()
    controller.overlay = SubtitleOverlay(
        text_queue=controller.queue,
        config=controller.config,
        on_restart_pipeline=controller._restart_pipeline_safe,
        on_apply_app_preset=controller.apply_app_preset_from_overlay,
        on_detect_language=controller.detect_language,
        on_language_detected=controller._on_language_detected,
        on_cancel_detection=controller._cancel_language_detection,
    )
    controller.overlay._timer.stop()
    controller._start_pipeline(detect_language=True)
    yield controller
    controller.overlay.close()
    qapp.processEvents()


def _detected(
    ctl: AppController, language: str | None, detection_id: int | None = None
) -> None:
    ctl.queue.put(
        CaptionUpdate(
            text="", is_final=False, language="en", ts_mono=0.0,
            detected_language=language,
            detection_id=detection_id or ctl.pipeline.request_id,
        )
    )
    ctl.overlay._poll_queue()


def test_startup_detects_and_loads_preset_without_restart(ctl) -> None:
    assert not ctl.overlay.detect_btn.isEnabled()
    _detected(ctl, "fr")
    assert (ctl.config["language"], ctl.config["app_preset"]) == ("fr", "video-fr-es")
    assert len(FakePipeline.created) == 1
    assert ctl.pipeline.swapped_to == "fr"
    assert not ctl.pipeline.detecting_language
    assert ctl.overlay.detect_btn.isEnabled()
    assert "francés" in ctl.overlay.notice_label.text()


def test_restarts_when_preset_uses_another_model(ctl) -> None:
    ctl.config["model"] = "small"
    _detected(ctl, "fr")
    assert len(FakePipeline.created) == 2
    assert ctl.config["model"] == "large-v3-turbo"
    assert not ctl.pipeline.detecting_language


def test_unknown_language_keeps_everything(ctl) -> None:
    before = dict(ctl.config)
    _detected(ctl, None)
    assert ctl.config == before
    assert not ctl.pipeline.detecting_language
    assert "inglés" in ctl.overlay.notice_label.text()


def test_button_detects_again(ctl) -> None:
    _detected(ctl, "fr")
    ctl.overlay.detect_btn.click()
    assert ctl.pipeline.detecting_language
    assert not ctl.overlay.detect_btn.isEnabled()


def test_button_starts_a_stopped_pipeline(ctl) -> None:
    ctl.pipeline.stop()
    ctl._cancel_language_detection()
    ctl.overlay.detect_btn.click()
    assert ctl.pipeline.running and ctl.pipeline.detecting_language


@pytest.mark.parametrize("choice", ["preset", "language"])
def test_manual_choice_cancels_detection(ctl, choice: str) -> None:
    if choice == "preset":
        ctl.apply_app_preset_from_overlay("video-en-es")
    else:
        ctl.overlay._set_language("de")
    assert not ctl.pipeline.detecting_language
    assert ctl.overlay.detect_btn.isEnabled()


def test_choosing_the_active_language_or_preset_cancels(ctl) -> None:
    ctl.overlay._set_language("en")
    assert not ctl.pipeline.detecting_language

    ctl.detect_language()
    selector = ctl.overlay.preset_selector
    selector.activated.emit(selector.currentIndex())
    assert not ctl.pipeline.detecting_language
    assert ctl.overlay.detect_btn.isEnabled()
    assert len(FakePipeline.created) == 1


def test_late_result_does_not_override_the_user(ctl) -> None:
    ctl.apply_app_preset_from_overlay(None)
    _detected(ctl, "fr")
    assert ctl.config["language"] == "en"

    # Ni da por terminada una detección posterior.
    ctl.detect_language()
    _detected(ctl, "fr", detection_id=ctl.pipeline.request_id - 1)
    assert ctl.config["language"] == "en" and ctl.pipeline.detecting_language


def test_changing_monitor_keeps_pending_detection(ctl) -> None:
    ctl._apply_config_runtime(
        {**ctl.config, "audio_monitor": "b.monitor"}, trace_reason="settings"
    )
    assert len(FakePipeline.created) == 2
    assert ctl.pipeline.detecting_language
    assert not ctl.overlay.detect_btn.isEnabled()


@pytest.mark.parametrize(("picked", "final"), [(None, "fr"), ("de", "de")])
def test_result_during_settings_waits_for_close(
    ctl, monkeypatch: pytest.MonkeyPatch, picked: str | None, final: str
) -> None:
    class FakeDialog(QtWidgets.QDialog):
        def __init__(self, parent, config, controller) -> None:
            super().__init__(parent)
            self.cfg = dict(config)

        def apply_saved_geometry(self, fallback_center) -> None: ...

        def geometry_snapshot(self) -> dict:
            return {}

        def result_config(self) -> dict:
            return {**self.cfg, **({"language": picked} if picked else {})}

        def exec(self) -> int:
            _detected(ctl, "fr")
            assert ctl.config["language"] == "en"
            return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(app_module, "SettingsDialog", FakeDialog)
    ctl.open_settings()
    assert ctl.config["language"] == final
    assert not ctl.pipeline.detecting_language
