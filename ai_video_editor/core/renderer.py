import subprocess
import os
import json

class VideoRenderer:
    """
    Renderiza el vídeo final usando FFMPEG directamente para aprovechar
    la aceleración por hardware (NVENC de NVIDIA). Es 10x - 50x más rápido
    que MoviePy y no sobrecarga la RAM.
    """
    def __init__(self, hardware_accel="nvenc"):
        self.hardware_accel = hardware_accel

    def render_edl(self, video_path, decisions, output_path="output_final.mp4"):
        """
        Toma el video original y una Edit Decision List (decisiones) del LLM,
        y construye un script de filtro complejo (filter_complex) de ffmpeg.
        """
        print(f"[Renderizador] Generando script de FFmpeg para renderizado (Aceleración: {self.hardware_accel})...")

        # Validar si el archivo existe para no fallar (útil si lo ejecutamos sin video real)
        if not os.path.exists(video_path):
             print(f"Advertencia: Video {video_path} no encontrado. Creando mock de comando...")
             video_path = "mock_video.mp4"

        # Filtrar solo las decisiones que mantienen contenido
        clips = [d for d in decisions if d["action"] in ["keep", "zoom"]]

        if not clips:
            print("No hay clips para renderizar.")
            return

        filter_complex = ""
        inputs_concat = ""

        for i, clip in enumerate(clips):
            start = clip["start"]
            end = clip["end"]

            # Recortar video y audio para cada fragmento
            # Si la acción es 'zoom', aplicamos crop/escala.
            if clip.get("action") == "zoom":
                # Zoom del 120% al centro
                filter_complex += f"[0:v]trim=start={start}:end={end},setpts=PTS-STARTPTS,scale=iw*1.2:ih*1.2,crop=iw/1.2:ih/1.2[v{i}]; "
            else:
                filter_complex += f"[0:v]trim=start={start}:end={end},setpts=PTS-STARTPTS[v{i}]; "

            filter_complex += f"[0:a]atrim=start={start}:end={end},asetpts=PTS-STARTPTS[a{i}]; "

            inputs_concat += f"[v{i}][a{i}]"

        # Concatenar todos los fragmentos
        filter_complex += f"{inputs_concat}concat=n={len(clips)}:v=1:a=1[outv][outa]"

        # Construir comando FFmpeg
        command = [
            'ffmpeg',
            '-y',  # Sobrescribir sin preguntar
            '-i', video_path,
            '-filter_complex', filter_complex,
            '-map', '[outv]',
            '-map', '[outa]'
        ]

        # Configurar encoder según hardware
        if self.hardware_accel == "nvenc":
            # Para RTX 4060: h264_nvenc o hevc_nvenc (H.265)
            command.extend([
                '-c:v', 'h264_nvenc',
                '-preset', 'p6',  # Preset de alta calidad/velocidad para NVENC nuevo
                '-tune', 'hq',
                '-rc', 'vbr',
                '-cq', '19',      # Calidad visual
                '-b:v', '0'
            ])
        else:
            # Fallback a CPU
            command.extend(['-c:v', 'libx264', '-preset', 'ultrafast'])

        command.extend(['-c:a', 'aac', output_path])

        print(f"[Renderizador] Ejecutando: {' '.join(command)}")

        try:
            subprocess.run(command, check=True)
            print(f"[Renderizador] Vídeo renderizado exitosamente en {output_path}")
        except subprocess.CalledProcessError as e:
            print(f"[Error de Renderizado] FFmpeg falló: {e}")

        return command # Retornamos el comando para poder inspeccionarlo en las pruebas
