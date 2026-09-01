import ollama
from .base import ModelProvider
class OllamaProvider(ModelProvider):
    def __init__(self,model:str):
        self.model=model

    def generate(self,prompt:str)->str:
        response=ollama.generate(
            model=self.model,
            prompt=prompt
        )
        return response["response"]

    def chat(self, messages:list[dict])->str:
        response=ollama.chat(
            model=self.model,
            messages=messages
        )
        return response["message"]["content"]
    