from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from src.asr.engine import WhisperEngine
from src.asr.language_detect import (
    MAX_SPEECH_SEC,
    MAX_WAIT_SEC,
    MIN_SPEECH_SEC,
    RETRY_SPEECH_SEC,
    judge_language,
)
from src.asr.languages import AVAILABLE_LANGUAGES
from src.asr.phrases import (
    MIN_PHRASE_SEC,
    STALL_SEC,
    cut_time,
    find_cut,
    join_words,
    split_sentences,
)
from src.asr.streaming import LocalAgreementStreamer, take_prefix
from src.asr.translate import Translator, create_translator, translator_fingerprint
from src.asr.types import CaptionUpdate
from src.audio.backends import AudioStream
from src.audio.capture import AudioRingBuffer, ChunkPump
from src.audio.devices import resolve_backend
from src.config import (
    effective_latency_profile,
    effective_translation_decode,
)
from src.debug.live_metrics import PERF
from src.debug.trace import SessionTracer

logger = logging.getLogger(__name__)

# Cada cuánto se mira si ya hay voz suficiente para detectar el idioma.
_DETECT_POLL_SEC = 0.3
# Únicos en todo el proceso: un resultado de un pipeline anterior nunca coincide.
_detection_ids = itertools.count(1)


@dataclass(frozen=True)
class _TxJob:
    seq: int
    text: str
    language: str
    is_partial: bool = False
    gen: int = 0
    # Traducción definitiva de una frase cerrada: nunca se descarta por coalescing.
    closes_phrase: bool = False
    # Tras este cierre sigue en pantalla el principio de la frase siguiente.
    has_rest: bool = False


@dataclass(frozen=True)
class TxCheckpoint:
    src: str
    es: str


@dataclass(frozen=True)
class StickyPlan:
    to_translate: str
    es_prefix: str | None
    append: bool
    emit_es: str | None = None


def plan_sticky_translation(
    checkpoints: list[TxCheckpoint], text: str
) -> StickyPlan:
    """Planifica qué traducir reutilizando el checkpoint-prefijo más largo.

    Solo se reutilizan oraciones completas: traducir suelto el resto de una oración
    y pegarlo detrás da español roto («Los» + «La ONU también» + «esperanzas de»).
    """
    sentences = split_sentences(text)
    reusable = {" ".join(sentences[: i + 1]) for i in range(len(sentences))}
    best: TxCheckpoint | None = None
    for cp in checkpoints:
        if cp.src in reusable and (
            best is None or len(cp.src) >= len(best.src)
        ):
            best = cp
    if best is not None and best.src == text:
        return StickyPlan(
            to_translate="", es_prefix=best.es, append=False, emit_es=best.es
        )
    if best is not None:
        delta = text[len(best.src) :].strip()
        return StickyPlan(to_translate=delta, es_prefix=best.es, append=False)
    return StickyPlan(to_translate=text, es_prefix=None, append=False)


def plan_off_translation(last_tx_src: str, text: str) -> StickyPlan:
    if last_tx_src and text.startswith(last_tx_src) and text != last_tx_src:
        return StickyPlan(
            to_translate=text[len(last_tx_src) :].strip(),
            es_prefix=None,
            append=True,
        )
    return StickyPlan(to_translate=text, es_prefix=None, append=False)


def translate_confirmed(
    text: str,
    *,
    source_lang: str,
    target_lang: str,
    translation_enabled: bool,
    translator: Translator,
    decode: dict[str, float | int] | None = None,
) -> str | None:
    """Traduce texto. Devuelve None si no aplica o falla."""
    if not translation_enabled:
        return None
    src = (source_lang or "").strip().lower()
    tgt = (target_lang or "es").strip().lower() or "es"
    if not text.strip() or src == tgt:
        return None
    try:
        out = translator.translate(text, src, tgt, decode=decode)
    except Exception:
        logger.exception("Error de traducción; se muestra solo ASR")
        return None
    return out if out is not None else None


class AsrPipeline:
    def __init__(
        self,
        config: dict[str, Any],
        out_queue: queue.Queue[CaptionUpdate],
        translator: Translator | None = None,
        tracer: SessionTracer | None = None,
    ) -> None:
        self.config = config
        self.out_queue = out_queue
        self._tracer = tracer
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._capture: AudioStream | None = None
        self._engine: WhisperEngine | None = None
        self._pump: ChunkPump | None = None
        self._tx_lock = threading.Lock()
        self._translator: Translator = (
            translator if translator is not None else create_translator(config)
        )
        self._tx_fingerprint = translator_fingerprint(config)
        profile = effective_latency_profile(config)
        self._streamer = LocalAgreementStreamer(
            agreement_n=int(profile["agreement_n"]),
            max_latency_sec=float(profile["max_latency_sec"]),
        )
        # Mismo acuerdo que con el original, sobre la traducción de la frase abierta:
        # al crecer se retraduce entera y cambia aunque el original ya no lo haga.
        # Solo alarga lo mostrado: corregirlo aquí duplicaba los cambios en pantalla, y
        # el cierre de la frase ya trae la traducción definitiva.
        self._tx_streamer = LocalAgreementStreamer(
            agreement_n=int(profile["translation_agreement_n"]),
            max_latency_sec=float(profile["max_latency_sec"]),
            replaces=False,
        )
        # Traducción retenida a la espera de acuerdo: sale al vencer el techo.
        self._tx_held: CaptionUpdate | None = None
        # Traducción ya visible de la frase que sigue a un cierre, en caracteres.
        self._tx_rest_chars = 0
        # Lo último aplicado. `config` no sirve: el overlay la cambia antes de avisar.
        self._tx_applied = self._tx_flags()
        self._caption_seq = 0
        self._last_committed = ""
        self._last_ui_committed = ""
        self._tx_stop = threading.Event()
        self._tx_thread: threading.Thread | None = None
        self._tx_pending_lock = threading.Lock()
        self._tx_pending_cv = threading.Condition(self._tx_pending_lock)
        self._tx_pending: _TxJob | None = None
        self._tx_closing: deque[_TxJob] = deque()
        self._stall_hypothesis = ""
        self._stall_since = 0.0
        self._empty_since: float | None = None
        self._tx_busy = False
        self._tx_job_gen = 0
        self._last_tx_committed = ""
        self._tx_checkpoints: list[TxCheckpoint] = []
        # Mientras está activo, el hilo ASR retiene el audio en vez de transcribirlo.
        self._detecting = threading.Event()
        self._detect_id = 0  # Última petición (hilo de la UI).
        self._detect_active_id = 0  # La que atiende el hilo ASR.
        self._detect_reported = False
        self._detect_tried_sec = 0.0
        self._detect_voice_since: float | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def detecting_language(self) -> bool:
        return self._detecting.is_set()

    def awaits_detection(self, detection_id: int | None) -> bool:
        """False si esa detección se canceló o la sustituyó otra."""
        return self._detecting.is_set() and detection_id == self._detect_id

    def request_language_detection(self) -> None:
        """Detecta el idioma con la voz que llegue desde ahora.

        El resultado sale por `out_queue`; hasta `end_language_detection` no se
        transcribe, para no hacerlo con el idioma equivocado.
        """
        self._detect_id = next(_detection_ids)
        self._detecting.set()

    def end_language_detection(self) -> None:
        self._detecting.clear()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return

        source = str(self.config.get("audio_monitor") or "")
        if not source:
            raise RuntimeError(
                "Selecciona un dispositivo de audio (monitor) en configuración."
            )

        profile = effective_latency_profile(self.config)
        buffer = AudioRingBuffer(
            max_seconds=float(self.config.get("buffer_trimming_sec", 15.0)) + 5.0
        )
        self._capture = resolve_backend().open_stream(source, buffer=buffer)
        self._engine = WhisperEngine(
            model_size=str(self.config.get("model", "medium")),
            device=str(self.config.get("device", "cuda")),
            compute_type=str(self.config.get("compute_type", "float16")),
            language=str(self.config.get("language", "en")),
            use_vad=bool(self.config.get("use_vad", True)),
            beam_size=int(profile["beam_size"]),
        )
        self._engine.load()
        self._preload_translator()
        self._capture.start()

        self._stop.clear()
        self._streamer = LocalAgreementStreamer(
            agreement_n=int(profile["agreement_n"]),
            max_latency_sec=float(profile["max_latency_sec"]),
        )
        self._caption_seq = 0
        self._last_committed = ""
        self._last_ui_committed = ""
        with self._tx_pending_lock:
            self._last_tx_committed = ""
            self._tx_checkpoints = []
            self._reset_agreed_translation()
            self._tx_pending = None
            self._tx_closing.clear()
        self._stall_hypothesis = ""
        self._empty_since = None
        self._ensure_tx_worker()
        self._thread = threading.Thread(
            target=self._loop, name="asr-pipeline", daemon=True
        )
        self._thread.start()

    def _preload_translator(self) -> None:
        with self._tx_lock:
            enabled = bool(self.config.get("translation_enabled", False))
            translator = self._translator
        if not enabled:
            return
        self._preload_translator_instance(translator)

    def _emit_notice(self, message: str) -> None:
        self.out_queue.put(
            CaptionUpdate(
                text="",
                is_final=False,
                language=str(self.config.get("language") or "en"),
                ts_mono=time.monotonic(),
                notice=message,
            )
        )

    def _notify_translator_device(self, translator: Translator) -> None:
        take = getattr(translator, "take_cpu_fallback_notice", None)
        if not callable(take):
            return
        message = take()
        if message:
            self._emit_notice(message)

    def _preload_translator_instance(self, translator: Translator) -> None:
        load = getattr(translator, "load", None)
        if not callable(load):
            return
        try:
            load()
            self._notify_translator_device(translator)
        except Exception:
            logger.exception(
                "No se pudo precargar el traductor; se intentará en el primer final"
            )

    def _tx_flags(self) -> tuple[bool, str]:
        return (
            bool(self.config.get("translation_enabled", False)),
            str(self.config.get("translation_sticky_mode") or "off").strip().lower(),
        )

    def _sticky_mode(self) -> str:
        with self._tx_lock:
            mode = str(self.config.get("translation_sticky_mode") or "off").strip().lower()
        return mode if mode in ("off", "committed", "partials") else "off"

    def apply_latency_settings(self, config: dict[str, Any]) -> None:
        """Hot-swap de modo/perfiles de latencia sin reiniciar Whisper ni captura."""
        for key in (
            "latency_mode",
            "latency_profiles",
            "agreement_n",
            "max_latency_sec",
            "min_chunk_seconds",
        ):
            if key in config:
                self.config[key] = config[key]
        profile = effective_latency_profile(self.config)
        self._streamer.agreement_n = max(1, int(profile["agreement_n"]))
        self._streamer.max_latency_sec = max(0.2, float(profile["max_latency_sec"]))
        self._tx_streamer.agreement_n = int(profile["translation_agreement_n"])
        self._tx_streamer.max_latency_sec = self._streamer.max_latency_sec
        if self._pump is not None:
            self._pump.min_chunk_seconds = float(profile["min_chunk_seconds"])
        if self._engine is not None:
            self._engine.beam_size = int(profile["beam_size"])

    def apply_language(self, config: dict[str, Any]) -> None:
        """Cambia de idioma sin recargar Whisper. Solo con el ASR retenido."""
        self.config = config
        if self._engine is not None:
            self._engine.language = str(config.get("language", "en"))
        self.apply_latency_settings(config)
        self.apply_translation_settings(config)

    def apply_translation_settings(self, config: dict[str, Any]) -> None:
        """Hot-swap de flags/decode; recrea Translator solo si cambia motor/enable."""
        fingerprint = translator_fingerprint({**self.config, **config})
        with self._tx_lock:
            for key in (
                "translation_enabled",
                "translation_target",
                "translation_sticky_mode",
                "translator_model",
                "device",
                "language",
                "translation_decode_preset",
                "translation_profiles",
            ):
                if key in config:
                    self.config[key] = config[key]
            flags = self._tx_flags()
            need_recreate = fingerprint != self._tx_fingerprint
            if need_recreate:
                self._translator = create_translator(self.config)
                self._tx_fingerprint = fingerprint
            translator = self._translator
            enabled = bool(self.config.get("translation_enabled", False))
        # Apagada no llegan los cierres: lo guardado puede ser de otra frase.
        if flags != self._tx_applied:
            self._tx_applied = flags
            with self._tx_pending_lock:
                self._last_tx_committed = ""
                self._tx_checkpoints = []
                self._reset_agreed_translation()
                self._tx_pending = None
        if need_recreate and enabled:
            threading.Thread(
                target=self._preload_translator_instance,
                args=(translator,),
                name="tx-preload",
                daemon=True,
            ).start()

    def translation_snapshot(
        self,
    ) -> tuple[bool, str, Translator, dict[str, float | int]]:
        with self._tx_lock:
            enabled = bool(self.config.get("translation_enabled", False))
            target = str(self.config.get("translation_target") or "es")
            decode = effective_translation_decode(self.config)
            return enabled, target, self._translator, decode

    def _ensure_tx_worker(self) -> None:
        if self._tx_thread is not None and self._tx_thread.is_alive():
            return
        self._tx_stop.clear()
        self._tx_thread = threading.Thread(
            target=self._tx_loop, name="tx-worker", daemon=True
        )
        self._tx_thread.start()

    def _stop_tx_worker(self, timeout: float = 3.0) -> None:
        self._tx_stop.set()
        with self._tx_pending_cv:
            self._tx_pending = None
            self._tx_closing.clear()
            self._tx_pending_cv.notify_all()
        if self._tx_thread is not None:
            self._tx_thread.join(timeout=timeout)
        self._tx_thread = None

    def _schedule_translation(self, job: _TxJob) -> None:
        self._ensure_tx_worker()
        with self._tx_pending_cv:
            prev = self._tx_pending
            self._tx_job_gen += 1
            scheduled = _TxJob(
                seq=job.seq,
                text=job.text,
                language=job.language,
                is_partial=job.is_partial,
                gen=self._tx_job_gen,
                closes_phrase=job.closes_phrase,
                has_rest=job.has_rest,
            )
            if scheduled.closes_phrase:
                # El pendiente era de esta misma frase: el cierre lo sustituye.
                self._tx_pending = None
                self._tx_closing.append(scheduled)
            else:
                self._tx_pending = scheduled
            self._tx_pending_cv.notify()
        if self._tracer is not None:
            self._tracer.tx_schedule(
                seq=scheduled.seq,
                gen=scheduled.gen,
                is_partial=scheduled.is_partial,
                chars=len(scheduled.text),
                coalesced_prev_gen=prev.gen if prev is not None else None,
            )

    @staticmethod
    def _job_is_newer(candidate: _TxJob, current: _TxJob) -> bool:
        return candidate.gen > current.gen

    def _take_newer_job(self, current: _TxJob) -> _TxJob | None:
        """Saca el pendiente si es más nuevo que `current`. Con el lock cogido.

        Con un cierre en cola no: el pendiente ya es de la frase siguiente, y
        adelantarlo dejaría en pantalla la traducción de la frase anterior.
        """
        newer = self._tx_pending
        if newer is None or self._tx_closing or not self._job_is_newer(newer, current):
            return None
        self._tx_pending = None
        return newer

    def flush_translations(self, timeout: float = 2.0) -> None:
        """Espera a que el worker vacíe el pendiente (tests / apagado ordenado)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._tx_pending_lock:
                idle = (
                    self._tx_pending is None
                    and not self._tx_closing
                    and not self._tx_busy
                )
            if idle:
                return
            time.sleep(0.01)
        raise TimeoutError("timeout esperando traducciones pendientes")

    def _tx_loop(self) -> None:
        while not self._tx_stop.is_set():
            with self._tx_pending_cv:
                while (
                    self._tx_pending is None
                    and not self._tx_closing
                    and not self._tx_stop.is_set()
                ):
                    self._tx_pending_cv.wait(timeout=0.2)
                    self._release_expired_translation()
                if self._tx_stop.is_set():
                    return
                # Los cierres van primero: son de frases anteriores al pendiente.
                if self._tx_closing:
                    job = self._tx_closing.popleft()
                else:
                    job = self._tx_pending
                    self._tx_pending = None
                self._tx_busy = True

            assert job is not None
            try:
                if job.closes_phrase:
                    self._process_closing_job(job)
                else:
                    self._process_tx_job(job)
            finally:
                with self._tx_pending_lock:
                    self._tx_busy = False
                    self._tx_pending_cv.notify_all()

    def _advance_tx_state(
        self, *, sticky: bool, text: str, full_es: str | None
    ) -> None:
        if sticky:
            kept = [cp for cp in self._tx_checkpoints if text.startswith(cp.src)]
            if full_es is not None:
                kept = [cp for cp in kept if cp.src != text]
                kept.append(TxCheckpoint(text, full_es))
            self._tx_checkpoints = kept
            self._last_tx_committed = text
        else:
            self._last_tx_committed = text

    def _reset_agreed_translation(self, *, rest_chars: int = 0) -> None:
        self._tx_streamer.reset()
        self._tx_held = None
        self._tx_rest_chars = rest_chars

    def _agree_translation(self, update: CaptionUpdate) -> CaptionUpdate | None:
        """Lo que ya se puede enseñar de la frase abierta. Con el lock cogido."""
        full_es = update.translated_text or ""
        rest_chars, self._tx_rest_chars = self._tx_rest_chars, 0
        self._tx_held = None
        if self._tx_streamer.agreement_n == 1:
            # Queda apuntado lo visible, por si se sube el acuerdo a media frase.
            self._tx_streamer.resume(full_es)
            return update
        if rest_chars:
            self._tx_streamer.resume(take_prefix(full_es, rest_chars))
        shown = self._tx_streamer.push(full_es).committed
        if shown != full_es:
            self._tx_held = update
        return replace(update, translated_text=shown) if shown else None

    def _release_expired_translation(self) -> None:
        """Enseña lo retenido si venció el techo y no llega más texto. Con el lock."""
        held = self._tx_held
        if held is None or self._tx_pending is not None or self._tx_closing:
            return
        if self._tx_streamer.expire():
            self._tx_held = None
            self.out_queue.put(
                replace(held, translated_text=self._tx_streamer.committed)
            )

    def _process_closing_job(self, job: _TxJob) -> None:
        """Traduce la frase entera, oración a oración, y cierra su línea."""
        enabled, target_lang, translator, decode = self.translation_snapshot()
        t0 = time.monotonic()
        parts = [
            translate_confirmed(
                sentence,
                source_lang=job.language,
                target_lang=target_lang,
                translation_enabled=enabled,
                translator=translator,
                decode=decode,
            )
            for sentence in split_sentences(job.text)
        ]
        self._notify_translator_device(translator)
        translated = "" if None in parts else " ".join(p for p in parts if p)
        with self._tx_pending_lock:
            self._last_tx_committed = ""
            self._tx_checkpoints = []
            shown_chars = len(self._tx_streamer.committed)
            self._reset_agreed_translation(
                rest_chars=max(0, shown_chars - len(translated) - 1)
                if job.has_rest
                else 0
            )
        now = time.monotonic()
        self.out_queue.put(
            CaptionUpdate(
                text=job.text,
                is_final=True,
                language=job.language,
                ts_mono=now,
                translated_text=translated,
                seq=job.seq,
                reset_display=True,
            )
        )
        if self._tracer is not None:
            self._tracer.tx_done(
                seq=job.seq,
                gen=job.gen,
                decode_ms=(now - t0) * 1000.0,
                chars_in=len(job.text),
                chars_out=len(translated),
                is_partial=False,
                reused_checkpoint=False,
                ts_mono=now,
            )

    def _process_tx_job(self, job: _TxJob) -> None:
        while not self._tx_stop.is_set():
            sticky_mode = self._sticky_mode()
            sticky = sticky_mode != "off"
            with self._tx_pending_lock:
                newer = self._take_newer_job(job)
                if newer is not None:
                    job = newer
                    continue
                if sticky:
                    plan = plan_sticky_translation(list(self._tx_checkpoints), job.text)
                else:
                    plan = plan_off_translation(self._last_tx_committed, job.text)

            if plan.emit_es is not None:
                payload: CaptionUpdate | None = None
                continue_with: _TxJob | None = None
                with self._tx_pending_lock:
                    emit_seq = job.seq
                    if self._last_committed.startswith(job.text) or job.is_partial:
                        emit_seq = max(emit_seq, self._caption_seq)
                    emit_ts = time.monotonic()
                    payload = self._agree_translation(
                        CaptionUpdate(
                            text=job.text,
                            is_final=not job.is_partial,
                            language=job.language,
                            ts_mono=emit_ts,
                            translated_text=plan.emit_es,
                            seq=emit_seq,
                            translation_append=False,
                        )
                    )
                    self._advance_tx_state(
                        sticky=True, text=job.text, full_es=plan.emit_es
                    )
                    continue_with = self._take_newer_job(job)
                if payload is not None:
                    self.out_queue.put(payload)
                    if self._tracer is not None:
                        self._tracer.tx_done(
                            seq=payload.seq,
                            gen=job.gen,
                            decode_ms=0.0,
                            chars_in=0,
                            chars_out=len(payload.translated_text or ""),
                            is_partial=job.is_partial,
                            reused_checkpoint=True,
                            ts_mono=payload.ts_mono,
                        )
                if continue_with is not None:
                    job = continue_with
                    continue
                return

            to_translate = plan.to_translate
            if not to_translate:
                with self._tx_pending_lock:
                    self._advance_tx_state(
                        sticky=sticky, text=job.text, full_es=plan.es_prefix
                    )
                    newer = self._take_newer_job(job)
                    if newer is not None:
                        job = newer
                        continue
                return

            translation_enabled, target_lang, translator, decode = (
                self.translation_snapshot()
            )
            decode_t0 = time.monotonic()
            translated = translate_confirmed(
                to_translate,
                source_lang=job.language,
                target_lang=target_lang,
                translation_enabled=translation_enabled,
                translator=translator,
                decode=decode,
            )
            self._notify_translator_device(translator)
            decode_ms = (time.monotonic() - decode_t0) * 1000.0

            # Siempre emitir y avanzar la base aunque llegue un job más nuevo
            # durante el decode (anti-starvation de la línea ES).
            payload = None
            continue_with = None
            with self._tx_pending_lock:
                if translated is not None:
                    if sticky:
                        if plan.es_prefix:
                            full_es = f"{plan.es_prefix} {translated}".strip()
                        else:
                            full_es = translated
                        append = False
                        out_es = full_es
                    else:
                        full_es = None
                        append = plan.append
                        out_es = translated
                    emit_seq = job.seq
                    if (not job.is_partial) and self._last_committed.startswith(
                        job.text
                    ):
                        emit_seq = max(emit_seq, self._caption_seq)
                    elif job.is_partial:
                        emit_seq = max(emit_seq, self._caption_seq)
                    emit_ts = time.monotonic()
                    payload = CaptionUpdate(
                        text=job.text,
                        is_final=not job.is_partial,
                        language=job.language,
                        ts_mono=emit_ts,
                        translated_text=out_es,
                        seq=emit_seq,
                        translation_append=append,
                    )
                    if sticky:
                        payload = self._agree_translation(payload)
                    self._advance_tx_state(
                        sticky=sticky, text=job.text, full_es=full_es if sticky else None
                    )
                else:
                    self._advance_tx_state(
                        sticky=sticky, text=job.text, full_es=None
                    )
                continue_with = self._take_newer_job(job)

            if payload is not None:
                self.out_queue.put(payload)
                if self._tracer is not None:
                    self._tracer.tx_done(
                        seq=payload.seq,
                        gen=job.gen,
                        decode_ms=decode_ms,
                        chars_in=len(to_translate),
                        chars_out=len(payload.translated_text or ""),
                        is_partial=job.is_partial,
                        reused_checkpoint=False,
                        ts_mono=payload.ts_mono,
                    )
            elif self._tracer is not None:
                self._tracer.record(
                    "tx_skip",
                    seq=job.seq,
                    gen=job.gen,
                    decode_ms=round(decode_ms, 3),
                    chars_in=len(to_translate),
                    is_partial=job.is_partial,
                )

            if continue_with is not None:
                job = continue_with
                continue
            return

    def _maybe_schedule(
        self,
        text: str,
        *,
        language: str,
        seq: int,
        is_partial: bool,
        closes_phrase: bool = False,
        has_rest: bool = False,
    ) -> None:
        translation_enabled, target_lang, _, _ = self.translation_snapshot()
        src = language.strip().lower()
        tgt = (target_lang or "es").strip().lower() or "es"
        if not translation_enabled or src == tgt or not text.strip():
            return
        self._schedule_translation(
            _TxJob(
                seq=seq,
                text=text,
                language=language,
                is_partial=is_partial,
                closes_phrase=closes_phrase,
                has_rest=has_rest,
            )
        )

    def _emit_committed(self, committed: str, *, language: str, now: float) -> None:
        """Emite confirmado al instante; encola traducción async con coalescing.

        Con `captions_allow_rewrite=false` solo se envía al overlay lo que
        extiende el último texto ya mostrado (o el primer commit tras reset,
        cuando `_last_ui_committed` está vacío).
        El estado interno `_last_committed` sigue al streamer para no
        desincronizar commits posteriores.
        """
        prev = self._last_committed
        is_extension = bool(prev) and committed.startswith(prev) and committed != prev
        if is_extension:
            delta = committed[len(prev) :].strip()
            if not delta:
                self._last_committed = committed
                return

        allow_rewrite = bool(self.config.get("captions_allow_rewrite", True))
        ui_prev = self._last_ui_committed
        if not allow_rewrite and ui_prev:
            ui_extension = committed.startswith(ui_prev) and committed != ui_prev
            if not ui_extension:
                self._last_committed = committed
                return

        self._caption_seq += 1
        seq = self._caption_seq
        self._last_committed = committed
        self._last_ui_committed = committed

        self.out_queue.put(
            CaptionUpdate(
                text=committed,
                is_final=True,
                language=language,
                ts_mono=now,
                seq=seq,
                translation_append=is_extension,
            )
        )
        if self._tracer is not None:
            self._tracer.commit(
                seq=seq, text=committed, is_extension=is_extension, ts_mono=now
            )

        self._maybe_schedule(committed, language=language, seq=seq, is_partial=False)

    def _emit_partial(self, display: str, *, language: str, now: float) -> None:
        if not bool(self.config.get("captions_show_partials", False)):
            return
        self.out_queue.put(
            CaptionUpdate(
                text=display,
                is_final=False,
                language=language,
                ts_mono=now,
                seq=self._caption_seq,
            )
        )
        if self._tracer is not None:
            self._tracer.partial(seq=self._caption_seq, text=display)
        if self._sticky_mode() != "partials":
            return
        self._maybe_schedule(
            display, language=language, seq=self._caption_seq, is_partial=True
        )

    def stop(self, timeout: float = 30.0) -> None:
        """Para captura + ASR. Timeout alto: una inferencia Whisper puede superar 3 s."""
        self._stop.set()
        if self._capture is not None:
            self._capture.stop(timeout=min(timeout, 5.0))
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning(
                    "El hilo ASR no terminó en %.1fs; se continúa el apagado", timeout
                )
        self._thread = None
        self._capture = None
        self._pump = None
        self._engine = None
        self._stop_tx_worker(timeout=min(timeout, 5.0))

    def _loop(self) -> None:
        assert self._capture is not None and self._engine is not None
        profile = effective_latency_profile(self.config)
        self._pump = ChunkPump(
            self._capture.buffer,
            min_chunk_seconds=float(profile["min_chunk_seconds"]),
        )
        trim_sec = float(self.config.get("buffer_trimming_sec", 15.0))

        sample_rate = float(self._capture.buffer.sample_rate)
        while not self._stop.is_set():
            pump = self._pump
            if pump is None:
                break
            if self._detecting.is_set():
                self._detect_language_step()
                time.sleep(_DETECT_POLL_SEC)
                continue
            audio = pump.poll()
            if audio is None:
                time.sleep(0.05)
                continue

            language = str(self.config.get("language", "en"))
            audio_sec = float(audio.size) / sample_rate if audio.size else 0.0
            try:
                PERF.set_asr_busy(True)
                t0 = time.monotonic()
                hypothesis = self._engine.transcribe(audio)
                infer_ms = (time.monotonic() - t0) * 1000.0
            except Exception as exc:
                PERF.set_asr_busy(False)
                if self._tracer is not None:
                    self._tracer.asr_error(str(exc))
                self.out_queue.put(
                    CaptionUpdate(
                        text=f"[ASR error] {exc}",
                        is_final=True,
                        language=language,
                        ts_mono=time.monotonic(),
                    )
                )
                time.sleep(0.5)
                continue

            buf_sec = (
                self._capture.buffer.duration_seconds()
                if self._capture is not None
                else None
            )
            PERF.note_asr_infer(
                infer_ms=infer_ms, audio_sec=audio_sec, buffer_sec=buf_sec
            )

            if self._tracer is not None:
                self._tracer.asr_infer(
                    audio_sec=audio_sec,
                    infer_ms=infer_ms,
                    hyp_len=len(hypothesis or ""),
                    hyp_preview=hypothesis or None,
                )

            if not hypothesis:
                self._handle_empty_hypothesis(audio, language=language)
                continue
            self._empty_since = None

            result = self._streamer.push(hypothesis)
            now = time.monotonic()
            if result.newly_committed:
                self._emit_committed(result.committed, language=language, now=now)
            if result.partial:
                display = (result.committed + " " + result.partial).strip()
                self._emit_partial(display, language=language, now=now)

            self._maybe_close_phrase(
                audio, hypothesis, language=language, trim_sec=trim_sec
            )

    def _detect_language_step(self) -> None:
        assert self._capture is not None and self._engine is not None
        buffer = self._capture.buffer
        if self._detect_active_id != self._detect_id:
            self._detect_active_id = self._detect_id
            self._detect_reported = False
            self._detect_tried_sec = 0.0
            self._detect_voice_since = None
            open_phrase = self._stall_hypothesis or self._last_committed
            if open_phrase:
                self._close_phrase(
                    open_phrase, language=str(self.config.get("language", "en"))
                )
            # Lo anterior puede ser de otro vídeo, en otro idioma.
            buffer.clear()
            return
        if self._detect_reported:
            return

        try:
            audio = buffer.read_all()
            speech = self._engine.speech_only(audio)
            if not speech.size:
                # Guarda el último segundo por si arranca una palabra.
                buffer.discard(audio.size - buffer.sample_rate)
                self._detect_tried_sec = 0.0
                self._detect_voice_since = None
                return
            speech_sec = float(speech.size) / buffer.sample_rate
            if speech_sec < MIN_SPEECH_SEC:
                # Una palabra suelta no basta para cambiar de idioma, por mucho que
                # se espere: saldrá sola del buffer.
                self._detect_tried_sec = 0.0
                self._detect_voice_since = None
                return
            now = time.monotonic()
            if self._detect_voice_since is None:
                self._detect_voice_since = now
            timed_out = now - self._detect_voice_since >= MAX_WAIT_SEC
            # Una pausa larga puede sacar del buffer voz ya probada.
            self._detect_tried_sec = min(self._detect_tried_sec, speech_sec)
            if (
                self._detect_tried_sec
                and not timed_out
                and speech_sec < self._detect_tried_sec + RETRY_SPEECH_SEC
            ):
                return
            self._detect_tried_sec = speech_sec
            verdict = judge_language(
                self._engine.language_probs(speech),
                AVAILABLE_LANGUAGES,
                last_try=timed_out or speech_sec >= MAX_SPEECH_SEC,
            )
        except Exception:
            logger.exception("Falló la detección de idioma; se mantiene el actual")
            self._report_detected_language(None)
            return
        if self._tracer is not None:
            self._tracer.record(
                "language_detect",
                language=verdict.language,
                probability=round(verdict.probability, 3),
                speech_sec=round(speech_sec, 2),
                done=verdict.done,
            )
        if verdict.done:
            self._report_detected_language(verdict.language)

    def _report_detected_language(self, language: str | None) -> None:
        self._detect_reported = True
        self.out_queue.put(
            CaptionUpdate(
                text="",
                is_final=False,
                language=str(self.config.get("language", "en")),
                ts_mono=time.monotonic(),
                detection_id=self._detect_active_id,
                detected_language=language,
            )
        )

    def _handle_empty_hypothesis(self, audio: np.ndarray, *, language: str) -> None:
        """Descarta el silencio, pero no el audio de una frase a medias.

        Whisper puede devolver vacío una vez en mitad del habla (música encima): con
        una frase abierta se conserva el audio, y solo si el vacío dura `STALL_SEC`
        se cierra con lo último reconocido.
        """
        assert self._capture is not None
        now = time.monotonic()
        if self._empty_since is None:
            self._empty_since = now
        open_phrase = self._stall_hypothesis or self._last_committed
        if open_phrase:
            if now - self._empty_since < STALL_SEC:
                return
            self._close_phrase(open_phrase, language=language)
        # Guarda el último segundo por si arranca una palabra.
        self._capture.buffer.discard(audio.size - self._capture.buffer.sample_rate)

    def _maybe_close_phrase(
        self, audio: np.ndarray, hypothesis: str, *, language: str, trim_sec: float
    ) -> None:
        """Da por definitivo lo ya dicho y suelta su audio, sin retranscribirlo."""
        assert self._capture is not None and self._engine is not None
        now = time.monotonic()
        if hypothesis != self._stall_hypothesis:
            self._stall_hypothesis = hypothesis
            self._stall_since = now

        sample_rate = self._capture.buffer.sample_rate
        audio_sec = float(audio.size) / sample_rate
        stalled = now - self._stall_since >= STALL_SEC
        full = audio_sec > trim_sec
        has_sentence = (
            audio_sec >= MIN_PHRASE_SEC and len(split_sentences(hypothesis)) > 1
        )
        if not (stalled or full or has_sentence):
            return

        try:
            words = self._engine.transcribe_words(audio)
        except Exception:
            logger.exception("No se pudo cerrar la frase; se reintenta en el siguiente ciclo")
            return
        if not words:
            return
        cut = len(words) if stalled else find_cut(words, audio_sec, force=full)
        if cut <= 0:
            return

        self._capture.buffer.discard(
            int(cut_time(words, cut, audio_sec) * sample_rate)
        )
        closed = join_words(words[:cut])
        rest = join_words(words[cut:])
        # Lo confirmado más allá del corte ya se ve: sigue confirmado en la frase nueva.
        seen = take_prefix(
            rest, len(self._streamer.committed) - len(closed) - 1
        )
        self._close_phrase(closed, language=language, has_rest=bool(seen))
        if self._tracer is not None:
            self._tracer.buffer_trim(
                keep_sec=self._capture.buffer.duration_seconds()
            )

        # El resto ya estaba en pantalla: reemitirlo en el mismo ciclo evita que
        # desaparezca hasta la siguiente inferencia.
        if rest:
            self._streamer.resume(seen)
            result = self._streamer.push(rest)
            if result.committed:
                self._emit_committed(
                    result.committed, language=language, now=time.monotonic()
                )

    def _close_phrase(
        self, text: str, *, language: str, has_rest: bool = False
    ) -> None:
        self._streamer.reset()
        self._stall_hypothesis = ""
        self._last_committed = ""
        self._last_ui_committed = ""
        self._caption_seq += 1
        self.out_queue.put(
            CaptionUpdate(
                text=text,
                is_final=True,
                language=language,
                ts_mono=time.monotonic(),
                seq=self._caption_seq,
                reset_display=True,
            )
        )
        self._maybe_schedule(
            text,
            language=language,
            seq=self._caption_seq,
            is_partial=False,
            closes_phrase=True,
            has_rest=has_rest,
        )
