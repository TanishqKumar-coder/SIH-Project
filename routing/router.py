from inference.registry import ModelRegistry
from .classifier import IntentClassifier

class ModelRouter:
    def __init__(self):
        self.classifier=IntentClassifier()
        self.registry=ModelRegistry()

    def route(self,prompt:str)->dict:
        # Determin what kind of task is this
        intent=self.classifier.classify(prompt)

        # Convert intent into a model capability
        capability_map={
            "CODE":"coding",
            "GENERAL":"general",
        }
        capability=capability_map.get(intent)

        if capability is None:
            raise ValueError(
                f"No capability mapping exists for intent: {intent}"
            )

        # Find models that support this capability
        models=self.registry.find_by_capabilities(capability)

        if not models:
            raise RuntimeError(
                f"No model available for capability: {capability}"
            )

        # Select the first available model
        seleted_model=models[0]

        # Create the appropriate inference provider
        provider=self.registry.create_provider(seleted_model)

        response=provider.generate(prompt)

        return{
            "intent":intent,
            "capability":capability,
            "model":seleted_model.name,
            "model_id":seleted_model.model_id,
            "provider":seleted_model.provider,
            "response":response,
        }
