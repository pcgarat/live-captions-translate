from __future__ import annotations

import numpy as np

from src.asr.phrases import Word

_SAMPLE_RATE = 16000
# Sin VAD, por debajo de este nivel no suena nada (−60 dBFS).
_SILENCE_RMS = 1e-3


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
        except Exception as exc:
            if self.device == "cuda":
                raise RuntimeError(
                    "No se pudo inicializar CUDA para faster-whisper. "
                    "Revisa drivers NVIDIA / ctranslate2. "
                    f"Detalle: {exc}"
                ) from exc
            raise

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
