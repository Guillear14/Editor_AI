import numpy as np
import subprocess
import json
import os

class AudioAnalyzer:
    """
    Analiza el audio usando herramientas deterministas para detectar
    silencios y picos de volumen de forma rápida, precisa y sin consumir GPU.
    """
    def __init__(self, silence_threshold_db=-35, silence_duration=0.5):
        self.silence_threshold_db = silence_threshold_db
        self.silence_duration = silence_duration

    def detect_silences_ffmpeg(self, video_path):
        """
        Usa el filtro silencedetect de ffmpeg. Es extremadamente rápido.
        Retorna una lista de tuplas con el inicio y fin del silencio.
        """
        print("[Analizador] Detectando silencios con ffmpeg...")
        command = [
            'ffmpeg',
            '-i', video_path,
            '-af', f'silencedetect=noise={self.silence_threshold_db}dB:d={self.silence_duration}',
            '-f', 'null',
            '-'
        ]

        try:
            # ffmpeg manda los logs a stderr
            result = subprocess.run(command, stderr=subprocess.PIPE, text=True, check=True)
            output = result.stderr

            silences = []
            start = None
            for line in output.split('\n'):
                if 'silence_start' in line:
                    parts = line.split('silence_start: ')
                    if len(parts) > 1:
                        start = float(parts[1].split()[0])
                elif 'silence_end' in line:
                    parts = line.split('silence_end: ')
                    if len(parts) > 1:
                        end = float(parts[1].split()[0])
                        if start is not None:
                            silences.append((start, end))
                            start = None

            return silences
        except Exception as e:
            print(f"[Error en analizador] Error corriendo ffmpeg: {e}")
            return []

    def get_audio_energy(self, video_path, sample_rate=16000):
        """
        Extrae el RMS del audio en ventanas para encontrar 'picos' de energía
        (momentos donde el usuario levanta la voz).
        """
        print("[Analizador] Calculando perfiles de energía (volumen)...")
        # Extraer raw audio usando ffmpeg
        command = [
            'ffmpeg',
            '-i', video_path,
            '-f', 'f32le',
            '-acodec', 'pcm_f32le',
            '-ac', '1',
            '-ar', str(sample_rate),
            '-'
        ]

        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            raw_audio, _ = process.communicate()

            audio_data = np.frombuffer(raw_audio, dtype=np.float32)

            # Calcular RMS en ventanas (ej: 0.1 segundos)
            window_size = int(sample_rate * 0.1)
            # Asegurar que el audio es divisible por la ventana
            pad_size = window_size - (len(audio_data) % window_size)
            if pad_size != window_size:
                 audio_data = np.pad(audio_data, (0, pad_size))

            audio_data = audio_data.reshape(-1, window_size)
            rms = np.sqrt(np.mean(audio_data**2, axis=1))

            # Normalizar de 0 a 1
            max_rms = np.max(rms) if np.max(rms) > 0 else 1
            rms_normalized = rms / max_rms

            # Crear un mapeo de tiempo a energía
            energy_profile = []
            for i, e in enumerate(rms_normalized):
                energy_profile.append({
                    "start": round(i * 0.1, 2),
                    "end": round((i + 1) * 0.1, 2),
                    "energy": float(round(e, 3))
                })

            return energy_profile

        except Exception as e:
            print(f"[Error en analizador] Error procesando energía: {e}")
            return []
