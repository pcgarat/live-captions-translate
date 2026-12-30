Última modificación: 2026-12-30

# Intent: Fase 2.15 — Modelo y fluidez desde la barra del overlay

## Qué

- Cambiar el modelo de transcripción desde la barra del overlay.
- Un deslizador de tres posiciones: Estable, Equilibrado y Fluido.

## Por qué

Hoy ambas cosas exigen abrir Ajustes. Además, `stable` y `low` confirmaban a la
primera lectura (`agreement_n` = 1), así que apenas se distinguían en pantalla.

## Criterio de éxito

- Los dos cambios se hacen sin abrir Ajustes y se conservan al reiniciar.
- Las tres posiciones se distinguen a simple vista en la línea traducida.

## Fuera de alcance

- Elegir el traductor o la precisión de GPU desde el overlay.
- Más posiciones o ajustes finos en la barra: para eso está Ajustes.
