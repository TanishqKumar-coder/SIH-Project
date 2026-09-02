from unittest.mock import Mock

from routing.classifier import (
    IntentClassifier,
    ClassificationResult,
)


def test_keyword_classification_returns_code():

    classifier = IntentClassifier()

    result = classifier.classify(
        "Write a Python program to calculate factorial."
    )

    assert isinstance(result, ClassificationResult)
    assert result.task_type == "CODE"
    assert "coding" in result.capabilities
    assert "code_generation" in result.capabilities
    assert result.requires_vision is False
    assert result.requires_tools is False


def test_non_keyword_request_uses_llm_fallback():

    classifier = IntentClassifier()

    fake_provider = Mock()
    fake_provider.generate.return_value = "GENERAL"

    fake_registry = Mock()

    fake_registry.find_by_capabilities.return_value = [
    Mock()
]

    fake_registry.create_provider.return_value = (
        fake_provider
    )

    classifier.registry = fake_registry

    result = classifier.classify(
        "Why does refinery corrosion occur?"
    )

    assert isinstance(result, ClassificationResult)
    assert result.task_type == "GENERAL"
    assert "general" in result.capabilities

    fake_registry.find_by_capabilities.assert_called_once_with(
    ["classification"]
)

    fake_provider.generate.assert_called_once()


def test_llm_fallback_returns_code():

    classifier = IntentClassifier()

    fake_provider = Mock()
    fake_provider.generate.return_value = "CODE"

    fake_registry = Mock()

    fake_registry.find_by_capabilities.return_value = [
    Mock()
]

    fake_registry.create_provider.return_value = fake_provider

    classifier.registry = fake_registry

    result = classifier.classify(
        "Explain why this application keeps failing."
    )

    assert result.task_type == "CODE"
    assert "coding" in result.capabilities

    fake_registry.find_by_capabilities.assert_called_once_with(
    ["classification"]
)

    fake_provider.generate.assert_called_once()


def test_llm_fallback_returns_general():

    classifier = IntentClassifier()

    fake_provider = Mock()
    fake_provider.generate.return_value = "GENERAL"

    fake_registry = Mock()
    fake_registry.find_by_capabilities.return_value = [
    Mock()
]

    fake_registry.create_provider.return_value = (
        fake_provider
    )

    classifier.registry = fake_registry

    result = classifier.classify(
        "Why does refinery corrosion occur?"
    )

    assert result.task_type == "GENERAL"
    assert "general" in result.capabilities

    fake_registry.find_by_capabilities.assert_called_once_with(
    ["classification"]
)

    fake_provider.generate.assert_called_once()


def test_classifier_fails_without_classification_model():

    classifier = IntentClassifier()

    fake_registry = Mock()

    fake_registry.find_by_capabilities.return_value = []

    classifier.registry = fake_registry

    try:

        classifier.classify(
            "Explain the causes of corrosion."
        )

        assert False, "Expected RuntimeError"

    except RuntimeError as error:

        assert (
            str(error)
            == "No model available for classification."
        )

    fake_registry.find_by_capabilities.assert_called_once_with(
        ["classification"]
    )