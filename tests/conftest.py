"""Los tests no cargan modelos: ni GPU ni red.

Sin esto, activar la traducción en un test precarga Opus-MT de verdad en un hilo que
sigue vivo al salir, y el intérprete aborta.
"""

from __future__ import annotations

import ctranslate2


def _no_real_models(*_args, **_kwargs):
    raise RuntimeError("Los tests no cargan modelos reales")


# Para toda la sesión, no por test: el hilo de precarga puede sobrevivir a su test.
ctranslate2.Translator = _no_real_models
