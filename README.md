# AI Video Editor

Un editor de vídeo autónomo y local que utiliza inteligencia artificial para detectar silencios, picos de audio y generar cortes/zooms basados en texto.
El sistema es 100% local, usando `faster-whisper` para transcribir y `ollama` para el razonamiento de los cortes.
También utiliza el poder de renderizado de la GPU (`nvenc`).

## Requisitos
- FFmpeg instalado en tu sistema.
- Ollama instalado (`ollama run llama3`).
- Python 3.10+

## Instalación

```bash
pip install faster-whisper ollama numpy
```

## Uso

Para procesar un video:
```bash
python ai_video_editor/main.py mi_video.mp4 --style "Aplica zoom cuando se levanta la voz"
```

Para retroalimentar la memoria del modelo (In-Context Learning):
```bash
python ai_video_editor/main.py --feedback "Si hablo de código, aplica un recorte"
```
