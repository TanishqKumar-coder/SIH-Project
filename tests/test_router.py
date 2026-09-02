from routing.router import ModelRouter

router=ModelRouter()

test_prompts = [
    "Explain the basic purpose of an industrial refinery.",
    "Write a Python function that checks whether a number is prime.",
    "What is a P&ID used for?",
    "Debug this code and explain why it is failing.",
]

for prompt in test_prompts:
    print("\n"+"="*70)
    print(f"Prompt: {prompt}")
    result=router.route(prompt)

    print(f"Intent:      {result['intent']}")
    print(f"Capability:  {result['capability']}")
    print(f"Model:       {result['model']}")
    print(f"Provider:    {result['provider']}")
    
    print("\nResponse:")
    print(result["response"])