"""Cierre de frases: decide por dónde cortar el audio ya transcrito.

Sin Qt, sin GPU y sin hilos: recibe las palabras con sus tiempos y devuelve un
índice. El pipeline usa ese corte para descartar del buffer exactamente el audio
cuyo texto ya es definitivo; cortar a ciegas obligaría a transcribirlo otra vez.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Con menos audio que esto no compensa cerrar: Whisper necesita contexto.
MIN_PHRASE_SEC = 6.0
# Audio que debe seguir al punto para creérselo: Whisper pone punto final a
# cualquier audio truncado, así que el del borde no significa nada.
MIN_TAIL_SEC = 1.0
# Hipótesis idéntica durante este tiempo = nadie habla; se cierra todo.
STALL_SEC = 2.0

_SENTENCE_END = re.compile(r"[.!?…。！？।؟۔][\"'»”’)\]]*$")
# «U.», «U.N.», «Dr.»: puntos que no cierran frase.
_ABBREVIATION = re.compile(
    r"^[\"'«“‘(\[]*(?:(?:\w\.)+|(?:mr|mrs|ms|dr|st|vs|prof|sr|sra|dra|jr|no|etc)\.)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Word:
    """Palabra tal cual la da Whisper: `text` conserva su espacio inicial."""

    text: str
    start: float
    end: float


def join_words(words: list[Word]) -> str:
    # Concatenar, no unir con espacios: en japonés las palabras no los llevan.
    return " ".join("".join(word.text for word in words).split())


def _ends_sentence(token: str, following: str) -> bool:
    token, following = token.strip(), following.strip()
    if not _SENTENCE_END.search(token) or _ABBREVIATION.match(token):
        return False
    return not following[:1].islower()


def split_sentences(text: str) -> list[str]:
    """Parte en oraciones completas; la última puede estar a medias."""
    # En japonés no hay espacio tras el punto: se separa ahí también.
    tokens = re.sub(r"([。！？])(?=[^\s」』）])", r"\1 ", text).split()
    out: list[str] = []
    start = 0
    for i in range(len(tokens) - 1):
        if _ends_sentence(tokens[i], tokens[i + 1]):
            out.append(" ".join(tokens[start : i + 1]))
            start = i + 1
    if start < len(tokens):
        out.append(" ".join(tokens[start:]))
    return out


def find_cut(words: list[Word], audio_sec: float, *, force: bool = False) -> int:
    """Cuántas palabras iniciales se pueden dar por definitivas (0 = ninguna).

    Corta en el último fin de oración con audio suficiente detrás. Con `force`
    (buffer lleno) y sin oración cerrada, corta en la pausa más larga.
    """
    limit = audio_sec - MIN_TAIL_SEC
    candidates = [i for i in range(1, len(words)) if words[i - 1].end <= limit]
    for i in reversed(candidates):
        if _ends_sentence(words[i - 1].text, words[i].text):
            return i
    if not force or not candidates:
        return 0
    # La primera mitad no: dejaría el buffer casi igual de lleno.
    late = [i for i in candidates if words[i - 1].end >= audio_sec / 2] or candidates
    return max(late, key=lambda i: (words[i].start - words[i - 1].end, i))


def cut_time(words: list[Word], cut: int, audio_sec: float) -> float:
    """Segundo del audio por donde cortar tras `cut` palabras."""
    end = words[cut - 1].end
    if cut < len(words):
        return (end + max(end, words[cut].start)) / 2
    return min(audio_sec, end + 0.2)
