import re
from inference.registry import ModelRegistry
from dataclasses import dataclass, field

@dataclass
class ClassificationResult:
    task_type:str
    capabilities: list[str]=field(default_factory=list)
    requires_vision: bool=False
    requires_tools: bool=False

class IntentClassifier:
    def __init__(self):
        self.registry = ModelRegistry()
        self.coding_keywords = re.compile(
            r"\b("
            r"python|javascript|typescript|java|c|c\+\+|c#|"
            r"sql|html|css|react|node|function|script|"
            r"algorithm|debug|debugging|refactor|compile|"
            r"class|method|variable|regex|json|api|query|"
            r"program|programming|code"
            r")\b",
            re.IGNORECASE
        )

    def classify(self, prompt:str)->ClassificationResult:
        if self.coding_keywords.search(prompt):
            return ClassificationResult(
                task_type="CODE",
                capabilities=["coding","code_generation"],
                requires_vision=False,
                requires_tools=False,
            )

        return self.llm_classify(prompt)
    
    def llm_classify(self,prompt:str)->ClassificationResult:
        models=self.registry.find_by_capabilities(["classification"])
        if not models:
            raise RuntimeError(
                "No model available for classification."
            )
        model_config=models[0]
        provider=self.registry.create_provider(model_config)
        classification_prompt = f"""You are a strict task classifier.Classify the user's request as exactly one of:
                                    CODE
                                    GENERAL

CODE means the user wants to:
- write code
- debug code
- modify code
- analyze code
- create a script
- write a program
- work with SQL or programming

GENERAL means:
- explanations
- summaries
- general knowledge
- document drafting
- reports
- business communication
- engineering explanations

Reply with ONLY:
CODE
or
GENERAL

User request:
{prompt}

Classification:
"""
        response=provider.generate(classification_prompt)
        decision=response.strip().upper()
        if "CODE" in decision:
            return ClassificationResult(
                task_type="CODE",
                capabilities=["coding","code_generation"],
                requires_vision=False,
                requires_tools=False,
            )

        return ClassificationResult(
            task_type="GENERAL",
            capabilities=["general","summarization",],
            requires_vision=False,
            requires_tools=False,
        )

