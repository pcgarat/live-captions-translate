"""Decide, a partir de las probabilidades de Whisper, qué idioma suena."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# Con menos voz Whisper confunde idiomas parecidos.
MIN_SPEECH_SEC = 2.0
# Voz nueva necesaria para que merezca la pena repetir la inferencia.
RETRY_SPEECH_SEC = 1.0
# Con esta voz se decide con lo que haya: el usuario está sin subtítulos.
MAX_SPEECH_SEC = 6.0
# Tope desde que hay voz para el primer intento, por si no llegan a juntarse los 6 s.
MAX_WAIT_SEC = 15.0
SURE_PROB = 0.8
FALLBACK_PROB = 0.5
# Por debajo, lo que suena no es ninguno de los candidatos.
MIN_CANDIDATES_MASS = 0.5


@dataclass(frozen=True)
class Verdict:
    """`done=False`: hace falta más voz. `done` sin idioma: no se ha reconocido."""

    done: bool
    language: str | None = None
    probability: float = 0.0


def judge_language(
    probs: Mapping[str, float], candidates: Iterable[str], *, last_try: bool
) -> Verdict:
    mine = {code: float(probs.get(code, 0.0)) for code in candidates}
    mass = sum(mine.values())
    if not mine or mass < MIN_CANDIDATES_MASS:
        return Verdict(done=last_try)
    best = max(mine, key=lambda code: mine[code])
    # Reparte entre candidatos lo que Whisper dio a idiomas que el usuario no usa.
    prob = mine[best] / mass
    if prob >= (FALLBACK_PROB if last_try else SURE_PROB):
        return Verdict(done=True, language=best, probability=prob)
    return Verdict(done=last_try, probability=prob)
