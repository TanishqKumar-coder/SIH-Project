from models.definitions import MODELS
from models.config import ModelConfig
from .base import ModelProvider
from .ollama import OllamaProvider
class ModelRegistry:
    def __init__(self):
        self.models=MODELS

    def list_models(self)->list[ModelConfig]:
        return self.models

    def get_model_by_id(self,model_id:str)->ModelConfig|None:
        for model in self.models:
            if model.model_id==model_id:
                return model
        return None

    def find_by_capabilities(self,capability:str)->list[ModelConfig]:
        return[
            model
            for model in self.models
            if capability in model.capabilities
        ]

    def create_provider(self,model:ModelConfig)->ModelProvider:
        if model.provider=="ollama":
            return OllamaProvider(model.model_id)
        raise ValueError(
            f"Unsupported provider: {model.provider}"
        )

    def score_model(self,model:ModelConfig, required_capabilities: list[str])->int:
        score=0
        for capability in required_capabilities:
            if capability in model.capabilities:
                score+=10
        return score

    def select_best_model(self,required_capabilities:list[str])->tuple[ModelConfig,int]:
        candidates=[]
        for model in self.models:
            score=self.score_model(model,required_capabilities)
            if score>0:
                candidates.append((score,model))
        if not candidates:
            raise RuntimeError(
            f"No model supports capabilities: "
            f"{required_capabilities}"
        )
        candidates.sort(key=lambda item: item[0],reverse=True)

        for score,model in candidates:
            provider=self.create_provider(model)
            if provider.is_available():
                return model,score

        raise RuntimeError(
        "No available model found for the requested capabilities."
    )