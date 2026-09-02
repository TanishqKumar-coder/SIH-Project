from unittest.mock import Mock

from models.config import ModelConfig
from routing.router import ModelRouter


def create_fake_model(
    name: str,
    model_id: str,
    capabilities: list[str],
) -> ModelConfig:

    return ModelConfig(
        name=name,
        model_id=model_id,
        provider="fake",
        model_type="llm",
        capabilities=capabilities,
    )


def test_general_task_routes_to_llama():

    router = ModelRouter()

    fake_classifier = Mock()
    fake_classification = Mock()

    fake_classification.task_type = "GENERAL"
    fake_classification.capabilities = ["general"]
    fake_classification.requires_vision = False
    fake_classification.requires_tools = False

    fake_classifier.classify.return_value = fake_classification

    router.classifier = fake_classifier

    result = router.route(
        "Explain the basic purpose of an industrial refinery."
    )

    assert result["task_type"] == "GENERAL"
    assert result["model_id"] == "llama3.2:3b"
    assert result["provider"] == "ollama"


def test_coding_task_routes_to_qwen():

    router = ModelRouter()

    result = router.route(
        "Write a Python function to calculate factorial."
    )

    assert result["task_type"] == "CODE"
    assert result["model_id"] == "qwen2.5-coder:3b"
    assert result["provider"] == "ollama"


def test_router_returns_score():

    router = ModelRouter()

    result = router.route(
        "Write a Python function."
    )

    assert result["score"] > 0


def test_no_capabilities_raises_error():

    router = ModelRouter()

    fake_classifier = Mock()

    fake_classification = Mock()

    fake_classification.capabilities = []
    fake_classification.task_type = "UNKNOWN"

    fake_classifier.classify.return_value = (
        fake_classification
    )

    router.classifier = fake_classifier

    try:

        router.route("Some task")

        assert False, "Expected RuntimeError"

    except RuntimeError as error:

        assert (
            str(error)
            == "Classifier returned no capabilities."
        )


def test_no_compatible_model_raises_error():

    router = ModelRouter()

    fake_classifier = Mock()

    fake_classification = Mock()

    fake_classification.capabilities = [
        "nonexistent_capability"
    ]

    fake_classification.task_type = "UNKNOWN"

    fake_classifier.classify.return_value = (
        fake_classification
    )

    router.classifier = fake_classifier

    try:

        router.route("Some task")

        assert False, "Expected RuntimeError"

    except RuntimeError as error:

        assert "No model available" in str(error)


def test_unavailable_best_model_falls_back():

    router = ModelRouter()

    fake_classifier = Mock()

    fake_classification = Mock()

    fake_classification.task_type = "CODE"
    fake_classification.capabilities = [
        "coding"
    ]
    fake_classification.requires_vision = False
    fake_classification.requires_tools = False

    fake_classifier.classify.return_value = (
        fake_classification
    )

    router.classifier = fake_classifier

    # Two fake models supporting the same capability.
    best_model = create_fake_model(
        "Best Coding Model",
        "best-coder",
        ["coding"],
    )

    fallback_model = create_fake_model(
        "Fallback Coding Model",
        "fallback-coder",
        ["coding"],
    )

    router.registry.list_models = Mock(
        return_value=[
            best_model,
            fallback_model,
        ]
    )

    best_provider = Mock()

    best_provider.is_available.return_value = False

    fallback_provider = Mock()

    fallback_provider.is_available.return_value = True

    fallback_provider.generate.return_value = (
        "Fallback response"
    )

    def create_provider(model):

        if model.model_id == "best-coder":
            return best_provider

        return fallback_provider

    router.registry.create_provider = create_provider

    result = router.route("Write some code.")

    assert result["model_id"] == "fallback-coder"
    assert result["response"] == "Fallback response"


def test_failed_model_falls_back_to_next_model():

    router = ModelRouter()

    fake_classifier = Mock()

    fake_classification = Mock()

    fake_classification.task_type = "CODE"
    fake_classification.capabilities = [
        "coding"
    ]
    fake_classification.requires_vision = False
    fake_classification.requires_tools = False

    fake_classifier.classify.return_value = (
        fake_classification
    )

    router.classifier = fake_classifier

    first_model = create_fake_model(
        "First Coding Model",
        "first-coder",
        ["coding"],
    )

    second_model = create_fake_model(
        "Second Coding Model",
        "second-coder",
        ["coding"],
    )

    router.registry.list_models = Mock(
        return_value=[
            first_model,
            second_model,
        ]
    )

    first_provider = Mock()

    first_provider.is_available.return_value = True
    first_provider.generate.side_effect = (
        RuntimeError("Inference failed")
    )

    second_provider = Mock()

    second_provider.is_available.return_value = True
    second_provider.generate.return_value = (
        "Recovered response"
    )

    def create_provider(model):

        if model.model_id == "first-coder":
            return first_provider

        return second_provider

    router.registry.create_provider = create_provider

    result = router.route("Write some code.")

    assert result["model_id"] == "second-coder"
    assert result["response"] == "Recovered response"