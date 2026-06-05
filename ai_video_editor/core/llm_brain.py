import json

class LLMBrain:
    """
    Se encarga de comunicarse con Ollama (o cualquier modelo local)
    para tomar decisiones de edición basadas en texto y metadatos de audio.
    """
    def __init__(self, model_name="llama3"):
        self.model_name = model_name

    def make_decisions(self, optimized_context, style_instructions, memory_rules):
        """
        Envía el contexto estructurado al LLM para obtener la EDL final.
        """
        print(f"[LLM] Analizando contexto con {self.model_name}...")

        import sys
        try:
            import ollama
        except ImportError:
            print("[Error] No se encontró ollama-python. Asegúrate de instalarlo con: pip install ollama")
            sys.exit(1)

        prompt = f"""
        Eres un editor de vídeo automatizado.

        INSTRUCCIONES DE ESTILO: {style_instructions}
        MEMORIA DE ESTILO: {memory_rules}

        CONTEXTO DEL VÍDEO (Oraciones y acústica):
        {json.dumps(optimized_context, indent=2)}

        INSTRUCCIÓN: Devuelve un JSON estricto con una lista de diccionarios.
        Cada diccionario debe tener:
        - "action": "keep", "cut", o "zoom"
        - "start": inicio del clip en segundos
        - "end": fin del clip en segundos
        - "reason": breve explicación (opcional)

        Solo responde JSON. No expliques nada más.
        """

        try:
            response = ollama.chat(model=self.model_name, messages=[{'role': 'user', 'content': prompt}])
            content = response['message']['content']

            # Intentar limpiar el markdown si el LLM envuelve el JSON en ```json ... ```
            if content.startswith("```json"):
                content = content[7:-3].strip()
            elif content.startswith("```"):
                content = content[3:-3].strip()

            return json.loads(content)
        except Exception as e:
            print(f"[Error] Fallo al parsear la respuesta del LLM o conectar con Ollama: {e}")
            return []
