import json
import os

class StyleMemory:
    """
    Gestiona la memoria a largo plazo del estilo de edición.
    En lugar de usar RAG pesado o fine-tuning, guarda "reglas heurísticas"
    validadas por el usuario en un archivo JSON y las inyecta en el prompt del LLM.
    """
    def __init__(self, memory_file="ai_video_editor/data/memory.json"):
        self.memory_file = memory_file
        # Asegurar directorio
        os.makedirs(os.path.dirname(self.memory_file), exist_ok=True)

        if not os.path.exists(self.memory_file):
            self.save_rules(["Cortar todos los silencios mayores a 0.5 segundos."])

    def load_rules(self):
        try:
            with open(self.memory_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get("rules", [])
        except Exception as e:
            print(f"[Memoria] Error leyendo archivo: {e}")
            return []

    def save_rules(self, rules):
        with open(self.memory_file, 'w', encoding='utf-8') as f:
            json.dump({"rules": rules}, f, indent=4)

    def add_feedback(self, new_rule):
        """Añade una nueva regla basada en feedback del usuario."""
        rules = self.load_rules()
        if new_rule not in rules:
            rules.append(new_rule)
            self.save_rules(rules)
            print(f"[Memoria] Nueva regla de estilo aprendida: {new_rule}")

    def get_memory_context(self):
        """Devuelve las reglas como un texto formateado para el prompt de Ollama."""
        rules = self.load_rules()
        if not rules:
            return "No hay reglas de estilo previas."

        context = "Reglas estrictas de edición que debes seguir:\n"
        for i, r in enumerate(rules, 1):
            context += f"{i}. {r}\n"
        return context
