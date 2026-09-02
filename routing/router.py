from inference.registry import ModelRegistry

from .classifier import IntentClassifier


class ModelRouter:

    def __init__(self):
        self.classifier = IntentClassifier()
        self.registry = ModelRegistry()

    def route(self, prompt: str) -> dict:

        # 1. Classify the task
        classification = self.classifier.classify(prompt)

        capabilities = classification.capabilities

        if not capabilities:
            raise RuntimeError(
                "Classifier returned no capabilities."
            )

        # 2. Build candidate model list
        candidate_models = []

        for model in self.registry.list_models():

            score = self.registry.score_model(
                model,
                capabilities
            )

            if score > 0:
                candidate_models.append(
                    (score, model)
                )

        if not candidate_models:
            raise RuntimeError(
                f"No model available for capabilities: "
                f"{capabilities}"
            )

        # 3. Highest score first
        candidate_models.sort(
            key=lambda item: item[0],
            reverse=True
        )

        # 4. Try models in order
        last_error = None

        for score, selected_model in candidate_models:

            provider = self.registry.create_provider(
                selected_model
            )

            # Check whether model is installed/available
            if not provider.is_available():
                continue

            try:

                response = provider.generate(prompt)

                return {
                    "task_type": classification.task_type,
                    "capabilities": classification.capabilities,
                    "requires_vision": classification.requires_vision,
                    "requires_tools": classification.requires_tools,
                    "model": selected_model.name,
                    "model_id": selected_model.model_id,
                    "provider": selected_model.provider,
                    "score": score,
                    "response": response,
                }

            except Exception as e:

                last_error = e

                print(
                    f"[Router] Model failed: "
                    f"{selected_model.name}"
                )

                continue

        # 5. No model succeeded
        if last_error:
            raise RuntimeError(
                "All candidate models failed during inference."
            ) from last_error

        raise RuntimeError(
            "No available candidate model was found."
        )