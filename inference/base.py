from abc import ABC, abstractmethod
class ModelProvider(ABC):
    @abstractmethod
    def generate(self,prompt:str)->str:
        pass
    @abstractmethod
    def chat(self,messages:list[dict])->str:
        pass
    @abstractmethod
    def is_available(self)->bool:
        pass