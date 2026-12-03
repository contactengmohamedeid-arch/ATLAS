"""
So far, whenever we wanted to use a different provider, we manually imported and instantiated its class.
This works, but imagine having 10 providers and needing to switch between them throughout ATLAS.
We need a central component to manage them.
The registry doesn't generate responses itself.


                 ATLAS
                   |
                   v
             Model Registry
                   |
          Select a provider
                   |
       ┌───────────┼───────────┐
       |           |           |
     Ollama       Groq     Hugging Face
       |           |           |
    llama3.2   GPT-OSS-20B   Hosted Model

"""


from typing import Any
from models.base import LLMProvider
from models.providers.ollama_provider import OllamaProvider
from models.providers.groq_provider import GroqProvider
from models.providers.hf_provider import HuggingFaceProvider


class ModelRegistry:

    def __init__(self):
        self._providers: dict[str, type[LLMProvider]] = {}

    def register(
        self,
        name: str,
        provider_class: type[LLMProvider],
    ) -> None:

        if not issubclass(provider_class, LLMProvider):  # This checks that the supplied class inherits from our common interface
            raise TypeError(
                f"{provider_class.__name__} must inherit from LLMProvider."
            )

        if name in self._providers:
            raise ValueError(
                f"Provider '{name}' is already registered."
            )

        self._providers[name] = provider_class

    def create(
        self,
        name: str,
        model_name: str,
        **kwargs: Any,   # **kwargs --> It allows us to pass additional provider-specific arguments 
    ) -> LLMProvider:

        provider_class = self._providers.get(name)  # it searches the dictionary for the requested provider

        if provider_class is None:
            raise ValueError(
                f"Unknown provider '{name}'. "
                f"Available providers: {self.available_providers()}"
            )

        return provider_class(
            model_name=model_name,
            **kwargs,
        )

    def available_providers(self) -> list[str]:

        return list(self._providers.keys())


def create_default_registry() -> ModelRegistry:

    registry = ModelRegistry()

    registry.register("ollama", OllamaProvider) # When someone requests the provider named ollama, use the OllamaProvider class.
    registry.register("groq", GroqProvider)
    registry.register("huggingface", HuggingFaceProvider)

    return registry