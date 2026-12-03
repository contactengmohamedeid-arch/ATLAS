# 1. understand the problem we're solving
# Lets say ATLAS supports 3 providers [ollama , groq , huggingface ] , Each provider communicates with its model differently.
# Ollama communicates with a local server - Groq communicates with a cloud API and requires an API key - Hugging Face can load models locally or communicate with hosted inference services
# With this code we will not need to modify the code whenever we add a new provider 









from abc import ABC, abstractmethod
from typing import AsyncIterator, TypedDict


class Message(TypedDict):  # TypedDict allows us to describe the expected keys and their types.
    role: str
    content: str


class LLMProvider(ABC):

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    async def generate(                                    # The model might take several seconds to generate an answer
        self,                                              # During that waiting period, asynchronous programming allows the application to work on other tasks rather than blocking the event loop
        messages: list[Message],                           
        temperature: float = 0.7,   # Temperature controls the randomness of token selection during generation
        max_tokens: int = 1024,     # the maximum number of tokens the model may generate in its response
    ) -> str:
        """
        Generate a complete response from the model.
        """
        pass

    @abstractmethod
    async def stream(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:  # asynchronous iterator allows us to retrieve elements asynchronously , That's useful when the next piece of data might arrive from a network connection
        """         
        Generate a response progressively.
        """
        pass