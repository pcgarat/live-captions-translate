from __future__ import annotations

import os

import numpy as np

from src.asr.phrases import Word

_SAMPLE_RATE = 16000
# Sin VAD, por debajo de este nivel no suena nada (−60 dBFS).
_SILENCE_RMS = 1e-3


def download_whisper(model_size: str) -> None:
    """Deja el modelo en la caché local; si ya está completo, vuelve enseguida."""
    from faster_whisper import download_model

    if not os.path.isdir(model_size):
        download_model(model_size)


class WhisperEngine:
    def __init__(
        self,
        model_size: str = "medium",
        device: str = "cuda",
        compute_type: str = "float16",
        language: str = "en",
        use_vad: bool = True,
        beam_size: int = 5,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.use_vad = use_vad
        self.beam_size = beam_size
        self._model = None

    def load(self) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "Falta faster-whisper. Activa el venv e instala requirements.txt."
            ) from exc

        try:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
            self._warm_up()
        except Exception as exc:
            # Suelta la VRAM ya: quien llama puede querer cargar otro modelo.
            self._model = None
            if self.device == "cuda":
                raise RuntimeError(
                    "No se pudo inicializar CUDA para faster-whisper. "
                    "Revisa drivers NVIDIA / ctranslate2. "
                    f"Detalle: {exc}"
                ) from exc
            raise

    def _warm_up(self) -> None:
        """Una inferencia corta: los pesos pueden caber y la memoria de trabajo no.

        Whisper rellena siempre hasta 30 s, así que un segundo reserva en el encoder
        lo mismo que cualquier audio.
        """
        segments, _info = self._model.transcribe(
            np.zeros(_SAMPLE_RATE, dtype=np.float32),
            language=self.language,
            beam_size=self.beam_size,
            temperature=0.0,
            without_timestamps=True,
        )
        list(segments)  # Es un generador: sin recorrerlo no se infiere nada.

    def speech_only(self, audio: np.ndarray) -> np.ndarray:
        """El audio sin silencios; vacío si no habla nadie."""
        if not audio.size:
            return audio
        if not self.use_vad:
            rms = float(np.sqrt(np.mean(np.square(audio))))
            return audio if rms > _SILENCE_RMS else audio[:0]
        from faster_whisper.vad import get_speech_timestamps

        spans = get_speech_timestamps(audio, sampling_rate=_SAMPLE_RATE)
        if not spans:
            return audio[:0]
        return np.concatenate([audio[s["start"] : s["end"]] for s in spans])

    def language_probs(self, speech: np.ndarray) -> dict[str, float]:
        if self._model is None:
            raise RuntimeError("El modelo ASR no está cargado. Llama a load() antes.")
        _language, _prob, probs = self._model.detect_language(speech)
        return dict(probs)

    def transcribe(self, audio: np.ndarray) -> str:
        if self._model is None:
            raise RuntimeError("El modelo ASR no está cargado. Llama a load() antes.")

        segments, _info = self._model.transcribe(
            audio,
            language=self.language,
            task="transcribe",
            vad_filter=self.use_vad,
            beam_size=self.beam_size,
            condition_on_previous_text=True,
            without_timestamps=True,
        )
        return " ".join(
            seg.text.strip() for seg in segments if seg.text.strip()
        ).strip()

    def transcribe_words(self, audio: np.ndarray) -> list[Word]:
        """Como `transcribe`, con tiempos por palabra. Más cara: solo al cerrar frase."""
        if self._model is None:
            raise RuntimeError("El modelo ASR no está cargado. Llama a load() antes.")

        segments, _info = self._model.transcribe(
            audio,
            language=self.language,
            task="transcribe",
            vad_filter=self.use_vad,
            beam_size=self.beam_size,
            condition_on_previous_text=True,
            word_timestamps=True,
        )
        return [
            Word(text=word.word, start=float(word.start), end=float(word.end))
            for seg in segments
            for word in (seg.words or [])
        ]
