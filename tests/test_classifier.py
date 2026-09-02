from routing.classifier import IntentClassifier
classifier = IntentClassifier()
test_prompts = [
    "Write a Python program to calculate factorial.",
    "Fix this JavaScript function.",
    "Explain the principles of thermodynamic cycles.",
    "Draft an approval note for the engineering department.",
    "What is the purpose of a P&ID?",
    "Debug this code and explain the error.",

    # Test LLM fallback
    "Why does my program crash when I enter a negative number?",
    "I need something that reads a CSV file and calculates the average.",
    "What are the main causes of corrosion in refinery pipelines?",
]

for prompt in test_prompts:
    result = classifier.classify(prompt)

    print(f"\nPrompt: {prompt}")
    print(f"Task Type: {result.task_type}")
    print(f"Capabilities: {result.capabilities}")
    print(f"Requires Vision: {result.requires_vision}")
    print(f"Requires Tools: {result.requires_tools}")