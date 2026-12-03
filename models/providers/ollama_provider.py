"""
ATLAS
  |
  | 1. Sends a message
  v
OllamaProvider
  |
  | 2. Sends an HTTP request
  v
Ollama Server
  |
  | 3. Runs llama3.2
  v
LLM Response
  |
  | 4. Returns the response
  v
ATLAS
"""

# TO RUN THE FILE --> python -m models.providers.ollama_provider

# What happens in an HTTP request :
# Think of Ollama as a separate application running on your computer. 
# Your Python code doesn't directly call the model's internal Python functions. Instead, it communicates with Ollama through an API

# HTTP: The communication protocol.
# POST: An HTTP method used to send data to a server.
# JSON: The format in which we'll send messages and receive responses.
# HTTPX: A Python library that sends HTTP requests.
# Async: Allows Python to wait for a response without blocking the entire asynchronous application

# ==========================================================================================================================================================

import json
from typing import AsyncIterator
import httpx
from models.base import LLMProvider, Message


class OllamaProvider(LLMProvider):

    def __init__(self , model_name: str , base_url: str = "http://localhost:11434" , timeout: float = 120.0,):
        super().__init__(model_name)

        self.base_url = base_url.rstrip("/")
        self.timeout = timeout


    # Instead of writing the same JSON structure twice, we created one method to build it :

    def _build_payload(self , messages: list[Message] , temperature: float , max_tokens: int , stream: bool, ) -> dict:
        return {
            "model": self.model_name,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

    async def generate(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> str:

        url = f"{self.base_url}/api/chat"

        payload = self._build_payload(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )



        try:
            async with httpx.AsyncClient(
                timeout=self.timeout
            ) as client:

                response = await client.post(
                    url,
                    json=payload,
                )

                response.raise_for_status()

                data = response.json()

        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama returned HTTP {exc.response.status_code}: "
                f"{exc.response.text}"
            ) from exc

        except httpx.RequestError as exc:
            raise RuntimeError(
                f"Could not connect to Ollama: {exc}"
            ) from exc

        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Ollama returned an invalid JSON response."
            ) from exc

        if "error" in data:
            raise RuntimeError(f"Ollama error: {data['error']}")

        try:
            return data["message"]["content"]

        except (KeyError, TypeError) as exc:
            raise RuntimeError(
                "Unexpected response structure from Ollama."
            ) from exc




    async def stream(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:

        url = f"{self.base_url}/api/chat"

        payload = self._build_payload(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout
            ) as client:

                async with client.stream(
                    "POST",
                    url,
                    json=payload,
                ) as response:

                    response.raise_for_status()

                    async for line in response.aiter_lines():

                        if not line:
                            continue

                        try:
                            data = json.loads(line)

                        except json.JSONDecodeError as exc:
                            raise RuntimeError(
                                "Ollama sent an invalid streaming response."
                            ) from exc

                        if "error" in data:
                            raise RuntimeError(
                                f"Ollama error: {data['error']}"
                            )

                        content = data.get(
                            "message", {}
                        ).get("content", "")

                        if content:
                            yield content

        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama returned HTTP {exc.response.status_code}: "
                f"{exc.response.text}"
            ) from exc

        except httpx.RequestError as exc:
            raise RuntimeError(
                f"Could not connect to Ollama: {exc}"
            ) from exc