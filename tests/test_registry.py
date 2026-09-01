from inference.registry import ModelRegistry
registry = ModelRegistry()
print("AVAILABLE MODELS")
for model in registry.list_models():

    print(
        f"{model.name} | "
        f"{model.model_type} | "
        f"{model.provider}"
    )

print("CODING MODELS")
coding_models = registry.find_by_capabilities("coding")
for model in coding_models:
    print(model.name)

print("GENERAL MODELS")
general_models = registry.find_by_capabilities("general")
for model in general_models:
    print(model.name)

print("CODING TASK")
coding_models=registry.find_by_capabilities("coding")
selected_model=coding_models[0]
provider=registry.create_provider(selected_model)
response=provider.generate("Write a Python function that checks if a number is prime.")
print(response)