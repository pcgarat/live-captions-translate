from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CaptionUpdate:
    text: str
    is_final: bool
    language: str
    ts_mono: float
    translated_text: str | None = None
    # Monotonic id por confirmación; la UI ignora traducción si ya hay un seq mayor.
    seq: int = 0
    # Si True, `translated_text` es un delta a concatenar (no sustituye la línea ES).
    translation_append: bool = False
    # Aviso operativo para el overlay (p. ej. fallback CPU); no altera captions.
    notice: str | None = None
    # Cierra la frase en pantalla y lo siguiente empieza otra. Con `text` (o con
    # `translated_text`) fija antes su versión definitiva, aunque sea más corta. Cada
    # línea se cierra con su propio update: la traducción llega después que el original.
    reset_display: bool = False
    # Fin de la detección de idioma con ese id; `detected_language` es None si no se
    # reconoció ninguno.
    detection_id: int | None = None
    detected_language: str | None = None
