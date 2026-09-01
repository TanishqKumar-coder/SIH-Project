from .config import ModelConfig
MODELS=[ModelConfig(
    name="Llama 3.2 3B",
    model_id="llama3.2:3b",
    provider="ollama",
    model_type="llm",
    capabilities=["general","reasoning","summarization","document_analysis","classification",],
    context_length=8192,
    supports_vision=False,
    supports_tools=True,
    min_vram_gb=4,
),
ModelConfig(
    name="Qwen 2.5 Coder 3B",
    model_id="qwen2.5-coder:3b",
    provider="ollama",
    model_type="llm",
    capabilities=["coding","code_generation","code_analysis","debugging","refactoring",],
    context_length=8192,
    supports_vision=False,
    supports_tools=True,
    min_vram_gb=4,
),
]