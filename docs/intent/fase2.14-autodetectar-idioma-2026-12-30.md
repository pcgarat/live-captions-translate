Última modificación: 2026-12-30

# Intent: Fase 2.14 — Autodetectar idioma al arrancar y a petición

## Qué

- Al arrancar, la app detecta el idioma que suena y carga su preset.
- Un botón pequeño con icono en la barra superior del overlay repite la
  detección cuando el usuario lo pulsa.

## Por qué

Hoy, al cambiar de vídeo hay que elegir a mano el idioma o su preset; si se
olvida, Whisper transcribe con el idioma equivocado.

## Criterio de éxito

- Arrancar con un vídeo en otro idioma instalado deja el preset correcto sin
  tocar nada.
- Tras cambiar de vídeo, un clic basta para pasar al idioma nuevo.
- Entre detecciones el idioma no cambia solo.

## Fuera de alcance

- Detección continua en segundo plano (descartada por el usuario).
- Varios idiomas a la vez en la misma frase.
