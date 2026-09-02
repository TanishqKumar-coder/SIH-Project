import ollama
from .base import ModelProvider
class OllamaProvider(ModelProvider):
    def __init__(self,model:str):
        self.model=model


    def is_available(self)->bool:
        try:
            response=ollama.list()
            for model_info in response.models:
                if model_info.model==self.model:
                    return True
            return False
        except Exception as e:
            print(f"Error checking model availability: {e}")
            return False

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
    