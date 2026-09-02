from routing.router import ModelRouter

router=ModelRouter()

test_prompts = [
    "Explain the basic purpose of an industrial refinery.",
    "Write a Python function that checks whether a number is prime.",
    "What is a P&ID used for?",
    "Debug this code and explain why it is failing.",
]

for prompt in test_prompts:
    print("\n" + "=" * 70)
    print(f"Prompt: {prompt}")

    result = router.route(prompt)

    print(f"Task Type:        {result['task_type']}")
    print(f"Capabilities:     {result['capabilities']}")
    print(f"Requires Vision:  {result['requires_vision']}")
    print(f"Requires Tools:   {result['requires_tools']}")
    print(f"Model:            {result['model']}")
    print(f"Model ID:         {result['model_id']}")
    print(f"Provider:          {result['provider']}")
    print(f"Score:             {result['score']}")
    print("\nResponse:")
    print(result["response"])