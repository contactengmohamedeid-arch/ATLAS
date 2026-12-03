import json
import os
from typing import AsyncIterator
import httpx
from models.base import LLMProvider, Message
# To run this code --> python -m models.providers.groq_provider


class GroqProvider(LLMProvider):

    def __init__(self , model_name: str , api_key: str | None = None , base_url: str = "https://api.groq.com/openai/v1" , timeout: float = 120.0,):
        super().__init__(model_name)

        self.api_key = api_key or os.getenv("GROQ_API_KEY")

        if not self.api_key:
            raise ValueError(
                "Groq API key not found. "
                "Set the GROQ_API_KEY environment variable."
            )

        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _build_payload(
        self,
        messages: list[Message],
        temperature: float,
        max_tokens: int,
        stream: bool,
    ) -> dict:

        return {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
            "stream": stream,
        }

    def _build_headers(self) -> dict:

        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def generate(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> str:

        url = f"{self.base_url}/chat/completions"

        payload = self._build_payload(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )

        headers = self._build_headers()

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout
            ) as client:

                response = await client.post(
                    url,
                    json=payload,
                    headers=headers,
                )

                response.raise_for_status()

                data = response.json()

        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Groq returned HTTP {exc.response.status_code}: "
                f"{exc.response.text}"
            ) from exc

        except httpx.RequestError as exc:
            raise RuntimeError(
                f"Could not connect to Groq: {exc}"
            ) from exc

        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Groq returned an invalid JSON response."
            ) from exc

        if "error" in data:
            raise RuntimeError(f"Groq error: {data['error']}")

        try:
            return data["choices"][0]["message"]["content"]

        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "Unexpected response structure from Groq."
            ) from exc

    async def stream(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:

        url = f"{self.base_url}/chat/completions"

        payload = self._build_payload(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        headers = self._build_headers()

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout
            ) as client:

                async with client.stream(
                    "POST",
                    url,
                    json=payload,
                    headers=headers,
                ) as response:

                    response.raise_for_status()

                    async for line in response.aiter_lines():

                        if not line.startswith("data:"):
                            continue

                        data_text = line[len("data:"):].strip()

                        if data_text == "[DONE]":
                            break

                        if not data_text:
                            continue

                        try:
                            data = json.loads(data_text)

                        except json.JSONDecodeError as exc:
                            raise RuntimeError(
                                "Groq sent an invalid streaming response."
                            ) from exc

                        if "error" in data:
                            raise RuntimeError(
                                f"Groq error: {data['error']}"
                            )

                        choices = data.get("choices", [])

                        if not choices:
                            continue

                        content = (
                            choices[0]
                            .get("delta", {})
                            .get("content")
                        )

                        if content:
                            yield content

        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Groq returned HTTP {exc.response.status_code}: "
                f"{exc.response.text}"
            ) from exc

        except httpx.RequestError as exc:
            raise RuntimeError(
                f"Could not connect to Groq: {exc}"
            ) from exc