import json

import sys

class Transcriber:
    def __init__(self, model_size="base", device="cuda"):
        self.model_size = model_size
        self.device = device

    def transcribe(self, video_path):
        """
        Realiza la transcripción con Whisper.
        Retorna segmentos a nivel de *oraciones*, no palabras,
        para ahorrar tokens del LLM.
        """
        print(f"[Transcriptor] Transcribiendo {video_path} con Faster-Whisper ({self.model_size})...")

        try:
            from faster_whisper import WhisperModel
        except ImportError:
            print("[Error] No se encontró faster-whisper. Asegúrate de instalarlo con: pip install faster-whisper")
            sys.exit(1)

        model = WhisperModel(self.model_size, device=self.device, compute_type="float16")
        segments, _ = model.transcribe(video_path, word_timestamps=False)
        return [{"text": s.text.strip(), "start": s.start, "end": s.end} for s in segments]

    def optimize_context_for_llm(self, sentences, silences, energy_profile):
        """
        Toma oraciones, silencios detectados y picos de energía
        y genera un resumen rico pero compacto para el LLM.
        """
        context_blocks = []

        # Umbral para considerar que hubo un 'pico de energía'
        energy_threshold = 0.7

        for sent in sentences:
            start = sent["start"]
            end = sent["end"]

            # Buscar si en este tiempo hubo alta energía
            high_energy = any(e["energy"] >= energy_threshold for e in energy_profile if start <= e["start"] <= end)

            block = {
                "text": sent["text"],
                "start": start,
                "end": end,
                "high_energy": high_energy
            }
            context_blocks.append(block)

        # Simplificar la lista de silencios (por ej, solo enviar los de más de 1s para que el LLM decida si cortarlos o acelerarlos)
        # Los silencios normales ya los cortaremos determinísticamente
        long_silences = [s for s in silences if (s[1] - s[0]) > 1.0]

        return {
            "sentences": context_blocks,
            "notable_silences": [{"start": s[0], "end": s[1], "duration": round(s[1]-s[0], 2)} for s in long_silences]
        }
