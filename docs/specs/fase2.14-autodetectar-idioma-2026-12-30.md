Última modificación: 2026-12-30

# Spec: Fase 2.14 — Autodetectar idioma al arrancar y a petición

**Estado:** aprobado (2026-12-30; cuándo detectar lo decidió el usuario).  
**Intent:** `docs/intent/fase2.14-autodetectar-idioma-2026-12-30.md`  
**Sustituye en parte:** la prohibición de auto-detect de las fases 1 a 2.9.

## Cuándo se detecta

Solo en dos momentos: al arrancar la app y al pulsar el botón del overlay. Nunca
por iniciativa propia entre medias, ni al reiniciar el pipeline por otro motivo.

Elegir a mano un idioma o un preset mientras se detecta cancela la detección, aunque
sea el que ya estaba activo.
Un reinicio del ASR por otro ajuste (monitor, modelo) la repite.

## Cómo se detecta

1. Se cierra la frase abierta y se descarta el audio previo, que puede ser del
   vídeo anterior.
2. Se espera a tener 2 s de voz. Ni el silencio ni una palabra suelta agotan la espera.
3. Whisper (el modelo ya cargado) da la probabilidad de cada idioma. Se compara
   solo entre los **candidatos**: todos los idiomas soportados.
4. Se acepta con probabilidad ≥ 0,8. Si no llega, se repite con más voz; a los
   6 s de voz (o 15 s después del primer intento) basta con ≥ 0,5. Si tampoco, se
   mantiene el idioma actual y se avisa.
5. Si los candidatos suman menos de 0,5 del total, suena un idioma que no está
   entre ellos: no se elige ninguno.

Mientras se detecta no se transcribe, pero el audio se guarda: al terminar se
transcribe desde el principio, salvo que haya que recargar Whisper.

## Qué preset se carga

El último usado con ese idioma (`language_presets` en config) y, si no hay,
`video-xx-es`. Si el idioma detectado ya es el activo y su preset no es de otro
idioma, no se toca nada.

Se aplica solo lo que depende del idioma: idioma, modelo Whisper, precisión,
traducción y modo de latencia, con los perfiles a los que apunten. **No** se aplican
dispositivo (`cuda`/`cpu`), monitor de audio, geometría, apariencia ni opciones de
presentación. Si el preset es para otro dispositivo, tampoco su modelo ni precisión.

Lo que no se aplicó (`app_preset_keys` en config) no cuenta como «modificado» en
Ajustes, y «Restaurar» o «Descartar» tampoco lo tocan.

Si solo cambia el idioma, Whisper no se recarga.

## UI

- Botón 🌐 junto al idioma, con tooltip; deshabilitado mientras detecta.
- Aviso «Detectando idioma…» mientras dura y otro con el resultado.
- Con Ajustes abierto, el resultado se aplica al cerrarlo; si allí se ha
  cambiado el idioma, gana lo elegido a mano.

## Always / Never

**Always:** inferencia fuera del hilo de Qt; sin GPU en los tests.  
**Never:** cambiar de idioma sin arranque o clic; mover la ventana o cambiar el
monitor al detectar; cloud.
