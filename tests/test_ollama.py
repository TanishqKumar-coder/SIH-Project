from inference.ollama import OllamaProvider
model=OllamaProvider("llama3.2:3b")

response=model.generate("Explain what an industrial refinery does in two sentences.")
print(response)