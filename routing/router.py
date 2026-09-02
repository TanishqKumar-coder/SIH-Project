from inference.registry import ModelRegistry
from .classifier import IntentClassifier

class ModelRouter:

    def __init__(self):
        self.classifier = IntentClassifier()
        self.registry = ModelRegistry()

    def route(self, prompt: str) -> dict:

        # 1. Classify the task
        classification = self.classifier.classify(prompt)

        # 2. Get the required capabilities
        capabilities = classification.capabilities

        if not capabilities:
            raise RuntimeError(
                "Classifier returned no capabilities."
            )

        # 3. Find candidate models
        candidate_models = []

        for capability in capabilities:
            models = self.registry.find_by_capabilities(
                capability
            )

            for model in models:
                if model not in candidate_models:
                    candidate_models.append(model)

        if not candidate_models:
            raise RuntimeError(
                f"No model available for capabilities: {capabilities}"
            )

        # 4. For now, choose the first candidate
        selected_model = candidate_models[0]

        # 5. Create inference provider
        provider = self.registry.create_provider(
            selected_model
        )

        # 6. Run inference
        response = provider.generate(prompt)

        # 7. Return full routing information
        return {
            "task_type": classification.task_type,
            "capabilities": classification.capabilities,
            "requires_vision": classification.requires_vision,
            "requires_tools": classification.requires_tools,
            "model": selected_model.name,
            "model_id": selected_model.model_id,
            "provider": selected_model.provider,
            "response": response,
        }