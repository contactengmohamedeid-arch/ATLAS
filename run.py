import asyncio
from dotenv import load_dotenv

from models.providers.hf_provider import HuggingFaceProvider


load_dotenv()


async def main():

    provider = HuggingFaceProvider(
        model_name="Qwen/Qwen2.5-7B-Instruct"
    )

    messages = [
        {
            "role": "user",
            "content": "Explain how Retrieval-Augmented Generation works."
        }
    ]

    # Test 1: Normal generation
    print("\n========== HUGGING FACE GENERATE TEST ==========\n")

    response = await provider.generate(
        messages=messages,
        temperature=0.7,
        max_tokens=300,
    )

    print(response)

    # Test 2: Streaming generation
    print("\n========== HUGGING FACE STREAM TEST ==========\n")

    async for chunk in provider.stream(
        messages=messages,
        temperature=0.7,
        max_tokens=300,
    ):
        print(chunk, end="", flush=True)

    print("\n\n========== TESTS COMPLETED ==========")


if __name__ == "__main__":
    asyncio.run(main())