import os
import argparse
from core.analyzer import AudioAnalyzer
from core.transcriber import Transcriber
from core.llm_brain import LLMBrain
from core.renderer import VideoRenderer
from core.memory import StyleMemory

class AIVideoPipeline:
    def __init__(self, video_path):
        self.video_path = video_path
        self.analyzer = AudioAnalyzer()
        self.transcriber = Transcriber()
        self.brain = LLMBrain()
        self.renderer = VideoRenderer(hardware_accel="nvenc") # Usando la GPU
        self.memory = StyleMemory()

    def run(self, style_instructions, output_path="final.mp4"):
        print(f"=== Iniciando Pipeline de Edición IA para {self.video_path} ===")

        # 1. Análisis Físico Rápido (ffmpeg, librosa/numpy)
        print("\n--- Fase 1: Percepción Físico-Acústica ---")
        silences = self.analyzer.detect_silences_ffmpeg(self.video_path)
        energy_profile = self.analyzer.get_audio_energy(self.video_path)

        # 2. Transcripción Lógica (Whisper)
        print("\n--- Fase 2: Percepción Lógica (Texto) ---")
        sentences = self.transcriber.transcribe(self.video_path)

        # Cruzar datos y optimizar contexto
        context = self.transcriber.optimize_context_for_llm(sentences, silences, energy_profile)

        # 3. Toma de Decisiones (Ollama)
        print("\n--- Fase 3: Toma de Decisiones (LLM) ---")
        memory_rules = self.memory.get_memory_context()
        decisions = self.brain.make_decisions(context, style_instructions, memory_rules)

        # Mostrar decisiones tomadas
        print(f"Decisiones generadas (EDL): {len(decisions)} clips")
        for d in decisions:
            print(f"  - [{d['start']}s - {d['end']}s] -> {d['action'].upper()} (Razón: {d.get('reason','')})")

        # 4. Renderizado Final (NVENC)
        print("\n--- Fase 4: Renderizado Físico ---")
        self.renderer.render_edl(self.video_path, decisions, output_path)

        print("\n=== Pipeline completado con éxito! ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Editor de Vídeo IA Autónomo")
    parser.add_argument("video", help="Ruta al video a editar")
    parser.add_argument("--style", default="Haz cortes limpios y aplica zoom cuando haya alta emoción.", help="Instrucciones para el LLM")
    parser.add_argument("--output", default="salida.mp4", help="Nombre del archivo de salida")
    parser.add_argument("--feedback", help="Si pasas este flag con un texto, se añade como nueva regla de estilo.")

    args = parser.parse_args()

    if args.feedback:
        memory = StyleMemory()
        memory.add_feedback(args.feedback)
        print("Saliendo después de actualizar la memoria.")
    else:
        pipeline = AIVideoPipeline(args.video)
        pipeline.run(args.style, args.output)
