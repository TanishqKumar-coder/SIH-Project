from inference.registry import ModelRegistry

def test_list_models():
    registry = ModelRegistry()
    models = registry.list_models()
    assert len(models) == 2


def test_get_model_by_id():
    registry = ModelRegistry()
    model = registry.get_model_by_id(
        "llama3.2:3b"
    )
    assert model is not None
    assert model.name == "Llama 3.2 3B"


def test_get_unknown_model():
    registry = ModelRegistry()
    model = registry.get_model_by_id(
        "model-that-does-not-exist"
    )
    assert model is None

def test_find_coding_model():
    registry = ModelRegistry()
    models = registry.find_by_capabilities(
        "coding"
    )
    assert len(models) == 1
    assert models[0].model_id == "qwen2.5-coder:3b"


def test_find_general_model():
    registry = ModelRegistry()
    models = registry.find_by_capabilities(
        "general"
    )
    assert len(models) == 1
    assert models[0].model_id == "llama3.2:3b"


def test_score_coding_model():
    registry = ModelRegistry()
    model = registry.get_model_by_id(
        "qwen2.5-coder:3b"
    )
    score = registry.score_model(
        model,
        ["coding", "code_generation"]
    )
    assert score == 20


def test_score_general_model():
    registry = ModelRegistry()
    model = registry.get_model_by_id(
        "llama3.2:3b"
    )
    score = registry.score_model(
        model,
        ["general", "summarization"]
    )
    assert score == 20