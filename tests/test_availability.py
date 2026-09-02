from inference.registry import ModelRegistry

registry = ModelRegistry()

for model in registry.list_models():
    provider = registry.create_provider(model)
    print(
        f"{model.name}: "
        f"{provider.is_available()}"
    )