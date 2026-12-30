"""Selector de modelo y deslizador estable-fluido del overlay (fase 2.15)."""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6 import QtCore, QtTest, QtWidgets

from src import app as app_module
from src.app import AppController
from src.asr.engine import WhisperEngine
from src.config import (
    LATENCY_SLIDER_MODES,
    WHISPER_MODELS,
    load_config,
    validate_config,
)
from src.ui.overlay import SubtitleOverlay


class FakePipeline:
    created: list[FakePipeline] = []
    broken_models: set[str] = set()
    gate = threading.Event()  # Cerrada, `start` se queda cargando.
    loaded_in: list[threading.Thread] = []

    def __init__(self, config, out_queue, tracer=None) -> None:
        self.config = config
        self.running = False
        self.stopped = False
        self.detecting_language = False
        self.latency: list[str] = []
        self.translation: list[bool] = []
        FakePipeline.created.append(self)

    def start(self) -> None:
        FakePipeline.loaded_in.append(threading.current_thread())
        FakePipeline.gate.wait(timeout=5)
        if self.config["model"] in self.broken_models:
            raise RuntimeError("CUDA out of memory")
        self.running = True

    def stop(self) -> None:
        self.running = False
        self.stopped = True

    def request_language_detection(self) -> None:
        self.detecting_language = True

    def awaits_detection(self, _detection_id) -> bool:
        return self.detecting_language

    def end_language_detection(self) -> None:
        self.detecting_language = False

    def apply_latency_settings(self, config) -> None:
        self.latency.append(config["latency_mode"])

    def apply_translation_settings(self, config) -> None:
        self.translation.append(config["translation_enabled"])


@pytest.fixture
def ctl(tmp_path, monkeypatch: pytest.MonkeyPatch):
    qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    FakePipeline.created = []
    FakePipeline.broken_models = set()
    FakePipeline.loaded_in = []
    FakePipeline.gate = threading.Event()
    FakePipeline.gate.set()
    downloads: list[str] = []
    monkeypatch.setattr(app_module, "download_whisper", downloads.append)
    monkeypatch.setattr(app_module, "AsrPipeline", FakePipeline)
    monkeypatch.setattr(app_module, "list_audio_sources", lambda: [])
    monkeypatch.setattr(
        app_module, "resolve_config_path", lambda: tmp_path / "config.json"
    )
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *_args: None)
    errors: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda _p, _t, text: errors.append(text)
    )
    controller = AppController()
    controller.downloads, controller.errors = downloads, errors
    controller.config = validate_config(
        {
            "model": "large-v3-turbo",
            "audio_monitor": "a.monitor",
            "window_width": 900,
            "always_on_top": False,
        }
    )
    controller.queue = queue.Queue()
    controller.overlay = SubtitleOverlay(
        text_queue=controller.queue,
        config=controller.config,
        on_change_model=controller.change_model,
        on_change_latency=controller.change_latency_mode,
        on_translation_changed=controller._hot_swap_translator,
        on_language_detected=controller._on_language_detected,
        on_open_settings=controller.open_settings,
        on_save_config=controller._save_config,
    )
    controller.overlay._timer.stop()
    controller._start_pipeline()
    controller.overlay.show()
    yield controller
    FakePipeline.gate.set()
    if controller.overlay is not None:
        controller.overlay.close()
    qapp.processEvents()


def _wait(condition) -> None:
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "no terminó a tiempo"
        QtTest.QTest.qWait(10)


def _open_and_pick(ctl: AppController, model: str) -> None:
    """Elige en la lista desplegada, con el teclado, como haría el usuario."""
    selector = ctl.overlay.model_selector
    selector.showPopup()
    view = selector.view()
    view.setCurrentIndex(selector.model().index(selector.findText(model), 0))
    QtTest.QTest.keyClick(view, QtCore.Qt.Key.Key_Return)


def _pick_model(ctl: AppController, model: str) -> None:
    _open_and_pick(ctl, model)
    _wait(lambda: not ctl.loading_model)


def _click_slider(ctl: AppController, fraction: float) -> None:
    slider = ctl.overlay.latency_slider
    x = max(1, round((slider.width() - 1) * fraction))
    QtTest.QTest.mouseClick(
        slider,
        QtCore.Qt.MouseButton.LeftButton,
        pos=QtCore.QPoint(x, slider.height() // 2),
    )


def test_model_change_reloads_whisper_and_is_saved(ctl) -> None:
    selector = ctl.overlay.model_selector
    assert [selector.itemText(i) for i in range(selector.count())] == list(
        WHISPER_MODELS
    )
    assert selector.currentText() == "large-v3-turbo"

    _pick_model(ctl, "small")
    assert ctl.downloads == ["small"]
    assert len(FakePipeline.created) == 2
    assert FakePipeline.created[0].stopped
    assert ctl.pipeline is FakePipeline.created[1] and ctl.pipeline.running
    assert FakePipeline.loaded_in[-1] is not threading.main_thread()
    assert ctl.pipeline.config is ctl.config
    assert load_config(ctl.config_path)["model"] == "small"
    assert selector.isEnabled() and selector.currentText() == "small"

    _pick_model(ctl, "small")
    assert len(FakePipeline.created) == 2


def test_download_keeps_captions_running(ctl, monkeypatch) -> None:
    release = threading.Event()
    monkeypatch.setattr(app_module, "download_whisper", lambda _m: release.wait(5))
    before = ctl.pipeline
    _open_and_pick(ctl, "large-v3")
    QtTest.QTest.qWait(150)
    assert ctl.pipeline is before and before.running
    assert "large-v3" in ctl.overlay.notice_label.text()
    release.set()
    _wait(lambda: not ctl.loading_model)
    assert before.stopped and ctl.config["model"] == "large-v3"


def test_failed_download_changes_nothing(ctl, monkeypatch) -> None:
    def fail(_model: str) -> None:
        raise OSError("sin red")

    monkeypatch.setattr(app_module, "download_whisper", fail)
    before = ctl.pipeline
    _pick_model(ctl, "large-v3")
    assert ctl.pipeline is before and before.running
    assert ctl.overlay.model_selector.currentText() == "large-v3-turbo"
    assert "se mantiene large-v3-turbo" in ctl.overlay.notice_label.text()
    assert ctl.errors == ["sin red"]


def test_loading_blocks_only_what_would_restart_the_asr(ctl) -> None:
    FakePipeline.gate.clear()
    ov = ctl.overlay
    _open_and_pick(ctl, "small")
    _wait(lambda: len(FakePipeline.created) == 2)
    QtTest.QTest.qWait(150)

    # Nada en disco hasta que cargue, aunque se guarde por otro motivo.
    ctl._save_config()
    assert load_config(ctl.config_path)["model"] == "large-v3-turbo"
    for widget in (ov.model_selector, ov.preset_selector, ov.detect_btn, ov.settings_btn):
        assert not widget.isEnabled()
    assert not ov._act_settings.isEnabled()
    ctl.change_model("medium")
    assert len(FakePipeline.created) == 2

    # El deslizador y la traducción sí responden, y llegan al pipeline nuevo.
    _click_slider(ctl, 1.0)
    ov.translate_btn.click()
    enabled = ov.translate_btn.isChecked()
    FakePipeline.gate.set()
    _wait(lambda: not ctl.loading_model)
    assert ctl.pipeline.latency[-1] == "low"
    assert ctl.pipeline.translation[-1] is enabled
    saved = load_config(ctl.config_path)
    assert (saved["model"], saved["latency_mode"]) == ("small", "low")
    assert saved["translation_enabled"] is enabled
    assert ov.settings_btn.isEnabled() and ov.preset_selector.isEnabled()


def test_pending_detection_moves_to_the_new_pipeline(ctl) -> None:
    ctl.detect_language()
    _pick_model(ctl, "small")
    assert ctl.pipeline.detecting_language
    assert "Detectando" in ctl.overlay.notice_label.text()
    assert not ctl.overlay.detect_btn.isEnabled()


def test_closing_while_loading_does_not_wait(ctl) -> None:
    FakePipeline.gate.clear()
    _open_and_pick(ctl, "small")
    _wait(lambda: len(FakePipeline.created) == 2)
    started = time.monotonic()
    ctl.shutdown()
    assert time.monotonic() - started < 1
    # `main` lo usa para no esperar a la descarga.
    assert ctl.loading_model
    assert load_config(ctl.config_path)["model"] == "large-v3-turbo"


def test_closing_just_after_loading_stops_the_new_pipeline(ctl) -> None:
    _open_and_pick(ctl, "small")
    _wait(lambda: len(FakePipeline.created) == 2)
    ctl._background[0].join(timeout=5)
    ctl.shutdown()
    assert FakePipeline.created[1].stopped
    assert not ctl.loading_model


def test_model_that_does_not_load_goes_back_to_the_previous_one(ctl) -> None:
    FakePipeline.broken_models = {"large-v3"}
    _pick_model(ctl, "large-v3")
    assert ctl.pipeline.running
    # El fallido suelta la VRAM antes de recargar el otro.
    assert FakePipeline.created[1].stopped
    assert ctl.config["model"] == "large-v3-turbo"
    assert ctl.overlay.model_selector.currentText() == "large-v3-turbo"
    assert load_config(ctl.config_path)["model"] == "large-v3-turbo"
    assert "se mantiene large-v3-turbo" in ctl.overlay.notice_label.text()
    assert ctl.errors == ["CUDA out of memory"]


def test_failed_rollback_is_told_and_same_model_can_be_retried(ctl) -> None:
    FakePipeline.broken_models = {"large-v3", "large-v3-turbo"}
    _pick_model(ctl, "large-v3")
    assert ctl.pipeline is None
    notice = ctl.overlay.notice_label.text()
    assert "no hay subtítulos" in notice and "se mantiene" not in notice
    assert ctl.overlay.model_selector.currentText() == "large-v3-turbo"

    FakePipeline.broken_models = set()
    _pick_model(ctl, "large-v3-turbo")
    assert ctl.pipeline.running


@pytest.mark.parametrize("key", ["Key_Down", "Key_Up", "Key_M"])
def test_keyboard_on_closed_model_list_does_not_reload(ctl, key: str) -> None:
    selector = ctl.overlay.model_selector
    QtTest.QTest.keyClick(selector, QtCore.Qt.Key[key])
    assert not ctl.loading_model
    assert selector.currentText() == "large-v3-turbo"
    # Las flechas abren la lista, para poder elegir sin ratón.
    assert selector.view().isVisible() is (key != "Key_M")
    selector.hidePopup()


def test_unlisted_model_is_shown(ctl) -> None:
    ctl.overlay.apply_config({**ctl.config, "model": "tiny"})
    assert ctl.overlay.model_selector.currentText() == "tiny"


@pytest.mark.parametrize(
    ("fraction", "mode", "label"),
    [(1.0, "low", "Fluido"), (0.5, "balanced", "Equilibrado")],
)
def test_slider_click_applies_without_restart(
    ctl, fraction: float, mode: str, label: str
) -> None:
    assert ctl.overlay.latency_label.text() == "Estable"
    _click_slider(ctl, fraction)
    assert ctl.config["latency_mode"] == mode
    assert ctl.pipeline.latency == [mode]
    assert len(FakePipeline.created) == 1
    assert ctl.overlay.latency_label.text() == label
    assert load_config(ctl.config_path)["latency_mode"] == mode

    _click_slider(ctl, 0.0)
    assert ctl.config["latency_mode"] == "stable"


def test_every_pixel_of_the_slider_applies(ctl) -> None:
    ov, slider = ctl.overlay, ctl.overlay.latency_slider
    picked: list[str] = []
    ov.on_change_latency = picked.append
    for x in range(1, slider.width()):  # QTest toma (0, 0) por el centro.
        for y in {0, slider.height() // 2, slider.height() - 1}:
            ov._sync_model_and_latency()
            picked.clear()
            QtTest.QTest.mouseClick(
                slider, QtCore.Qt.MouseButton.LeftButton, pos=QtCore.QPoint(x, y)
            )
            shown = LATENCY_SLIDER_MODES[slider.sliderPosition()]
            assert picked and picked[-1] == shown, (x, y)
            assert slider.value() == slider.sliderPosition(), (x, y)


def test_slider_can_be_dragged(ctl) -> None:
    slider = ctl.overlay.latency_slider
    left, y = QtCore.Qt.MouseButton.LeftButton, slider.height() - 1
    QtTest.QTest.mousePress(slider, left, pos=QtCore.QPoint(3, y))
    end = QtCore.QPoint(slider.width() - 3, y)
    QtTest.QTest.mouseMove(slider, end)
    assert ctl.config["latency_mode"] == "stable"
    QtTest.QTest.mouseRelease(slider, left, pos=end)
    assert ctl.config["latency_mode"] == "low"


def test_slider_works_with_keyboard(ctl) -> None:
    QtTest.QTest.keyClick(ctl.overlay.latency_slider, QtCore.Qt.Key.Key_Right)
    assert ctl.config["latency_mode"] == "balanced"


def test_own_profile_shows_its_name_and_can_be_left(ctl) -> None:
    ctl.config = validate_config(
        {
            **ctl.config,
            "latency_mode": "mio",
            "latency_profiles": {"mio": {"agreement_n": 4}},
        }
    )
    ctl.overlay.apply_config(ctl.config)
    assert ctl.overlay.latency_label.text() == "mio"
    # El tirador ya está en medio: el clic tiene que contar igualmente.
    _click_slider(ctl, 0.5)
    assert ctl.config["latency_mode"] == "balanced"
    assert "mio" in ctl.config["latency_profiles"]


def test_narrow_window_hides_new_controls_before_the_old_ones(ctl) -> None:
    ov = ctl.overlay
    widgets = (ov.latency_label, ov.model_selector, ov.latency_slider)
    ov._fit_chrome_width(900)
    assert not any(w.isHidden() for w in (*widgets, ov.preset_selector))
    ov._fit_chrome_width(400)
    assert all(w.isHidden() for w in widgets)
    assert not ov.preset_selector.isHidden()
    ov._fit_chrome_width(900)
    assert not ov.model_selector.isHidden()


@pytest.mark.parametrize("fails", [False, True])
def test_engine_load_includes_a_trial_inference(monkeypatch, fails: bool) -> None:
    """Los pesos caben pero la inferencia no: tiene que contar como fallo de carga."""
    ran: list[str] = []

    class Model:
        def __init__(self, *_args, **_kwargs) -> None: ...

        def transcribe(self, _audio, **_kwargs):
            def segments():
                ran.append("infer")
                if fails:
                    raise RuntimeError("CUDA out of memory")
                yield from ()

            return segments(), None

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Model))
    engine = WhisperEngine("large-v3")
    if fails:
        with pytest.raises(RuntimeError, match="out of memory"):
            engine.load()
        assert engine._model is None
    else:
        engine.load()
        assert engine._model is not None
    assert ran == ["infer"]
