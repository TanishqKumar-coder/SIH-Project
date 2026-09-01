from dataclasses import dataclass,field
@dataclass
class ModelConfig:
    name: str
    model_id: str
    provider: str
    model_type: str
    capabilities: list[str] = field(default_factory=list)
    context_length: int | None = None
    supports_vision: bool = False
    supports_tools: bool = False
    min_vram_gb: float | None = None