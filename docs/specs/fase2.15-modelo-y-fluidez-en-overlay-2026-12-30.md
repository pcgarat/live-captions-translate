Última modificación: 2026-12-30

# Spec: Fase 2.15 — Modelo y fluidez desde la barra del overlay

**Estado:** implementado; valores pendientes de validar en uso real.  
**Intent:** `docs/intent/fase2.15-modelo-y-fluidez-en-overlay-2026-12-30.md`  
**Sustituye en parte:** los perfiles de latencia de las fases 2.1 y 2.13.

## Selector de modelo

- Mismos modelos que Ajustes (`WHISPER_MODELS`).
- Se descarga con los subtítulos en marcha y se carga fuera del hilo de Qt. La config
  guardada solo cambia cuando el modelo funciona.
- Cargar incluye una inferencia de prueba: quedarse sin VRAM en ella cuenta como fallo.
  Si falla se vuelve al modelo anterior; si ese tampoco carga, se avisa de que no hay
  subtítulos y elegir cualquier modelo reintenta.
- Durante la carga se apagan preset, modelo, idioma, detección y Ajustes. El deslizador y
  «ES» siguen activos, y sus cambios se aplican al terminar.
- Cerrar la app durante una descarga no espera a que termine.
- Solo se elige con la lista desplegada: ni la rueda ni el teclado lo cambian cerrada.
- Límite conocido: la prueba es anterior a cargar el traductor. Si es él quien agota la
  VRAM, no se detecta. Desde Ajustes o con un preset, la carga sigue bloqueando la ventana.

## Deslizador

- Es el `latency_mode` de siempre: `stable`, `balanced` (nuevo) y `low`. Ajustes y
  overlay muestran lo mismo. Se aplica en caliente, sin recargar Whisper.
- Con un perfil de latencia propio, el tirador queda en medio y la etiqueta lleva su
  nombre. Moverlo o pulsarlo pasa a un modo de fábrica; el propio no se borra.
- Si la ventana es estrecha se ocultan, por este orden: etiqueta, modelo, deslizador
  y selector de preset.

## Parámetros

| | Estable | Equilibrado | Fluido |
| --- | --- | --- | --- |
| `agreement_n`: lecturas iguales antes de fijar el original | 3 | 2 | 1 |
| `translation_agreement_n` (nuevo): lo mismo para la traducción | 2 | 2 | 1 |
| `max_latency_sec`: tope de espera sin avances | 10 s | 1,5 s | 0,5 s |
| `min_chunk_seconds`: cada cuánto se transcribe | 0,5 s | 0,5 s | 0,5 s |
| `beam_size` de Whisper | 5 | 5 | 5 |

- `translation_agreement_n` es lo que hace útil el deslizador con una sola línea en
  español: la frase abierta se retraduce al crecer, y subir solo `agreement_n` dejaba
  las mismas correcciones en pantalla.
- El tope cuenta desde el último avance, no desde que empezó la frase.
- Si varias lecturas seguidas contradicen lo fijado, el original se corrige: Whisper pone
  punto en cada pausa y ese punto no puede parar el texto. La traducción solo se alarga;
  la corrige el tope de espera o el cierre de la frase.
- Al cerrar una frase, lo que ya se veía de la siguiente sigue en pantalla.
- En japonés se puede fijar texto entre caracteres: no hay espacios que esperar.
- Un perfil propio llamado `balanced`, anterior a esta fase, pasa a `balanced-usuario`.
- Un perfil propio guardado sin `translation_agreement_n` usa 1: se comporta como antes.

## Medición

Línea en español, `large-v3-turbo`, Opus-MT. Dos clips en inglés de 36 s (charla /
conversación). Pipeline y overlay reales con reloj simulado.

| | Aparece (mediana) | Queda definitiva (mediana) | Correcciones/min |
| --- | --- | --- | --- |
| Fluido | 0,5 / 0,8 s | 1,3 / 5,0 s | 22 / 29 |
| Equilibrado | 1,9 / 2,0 s | 2,4 / 3,0 s | 7,5 / 12 |
| Estable | 3,2 / 3,3 s | 3,2 / 3,3 s | 3 / 3 |

Límites de estos datos:

- El reloj supone 0,2-0,3 s por inferencia (spec 2.9). Con la GPU ocupada por otra
  instancia tardó 0,44-0,69 s: los retrasos reales crecen en ese caso.
- El retraso del español es aproximado: cada palabra se empareja con el original por
  su posición en el clip.
- Son 72 s de audio, en un idioma y con un modelo. Otros idiomas no se han medido.
- Bajar el intervalo a 0,35 s no adelantó el texto y subía el uso de GPU estimado del
  45 % al 61 %.

## Always / Never

**Always:** persistir ambos cambios; avisar mientras se carga un modelo.  
**Never:** dejar la app sin ASR por un modelo que no carga; escribir en un perfil propio
desde el deslizador.
