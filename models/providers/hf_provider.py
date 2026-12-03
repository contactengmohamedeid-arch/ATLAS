"""
Hugging Face is a platform hosting thousands of machine learning models, datasets, and development tools.

For this stage, we're interested in its Inference Providers service.

The architecture:
             ATLAS
               |
          LLMProvider
               |
       HuggingFaceProvider
               |
       Hugging Face Router
               |
       Inference Provider
               |
          Hosted Model
               |
          LLM Response
"""
# TO RUN THIS CODE -->  python -m models.providers.hf_provider

import os
from typing import AsyncIterator

from huggingface_hub import AsyncInferenceClient

from models.base import LLMProvider, Message


class HuggingFaceProvider(LLMProvider):

    def __init__(
        self,
        model_name: str,
        token: str | None = None,
        timeout: float = 120.0,
    ):
        super().__init__(model_name)

        self.token = token or os.getenv("HF_TOKEN")

        if not self.token:
            raise ValueError(
                "Hugging Face token not found. "
                "Set the HF_TOKEN environment variable."
            )

        self.client = AsyncInferenceClient(
            model=self.model_name,
            token=self.token,
            timeout=timeout,
        )

    async def generate(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> str:

        try:
            response = await self.client.chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False,
            )

            return response.choices[0].message.content or ""

        except IndexError as exc:
            raise RuntimeError(
                "Hugging Face returned an empty response."
            ) from exc

    async def stream(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:

        try:
            stream = await self.client.chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )

            async for chunk in stream:

                if not chunk.choices:
                    continue

                content = chunk.choices[0].delta.content

                if content:
                    yield content

        except Exception as exc:
            raise RuntimeError(
                f"Hugging Face streaming failed: {exc}"
            ) from exc