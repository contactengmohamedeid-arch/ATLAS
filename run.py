import asyncio
from dotenv import load_dotenv

from models.providers.groq_provider import GroqProvider


load_dotenv()


async def main():

    provider = GroqProvider(
        model_name="openai/gpt-oss-20b"
    )

    messages = [
        {
            "role": "user",
            "content": "Explain how Retrieval-Augmented Generation (RAG) works."
        }
    ]

    # Test 1: Normal generation
    print("\n========== GROQ GENERATE TEST ==========\n")

    response = await provider.generate(
        messages=messages,
        temperature=0.7,
        max_tokens=300,
    )

    print(response)

    # Test 2: Streaming generation
    print("\n========== GROQ STREAM TEST ==========\n")

    async for chunk in provider.stream(
        messages=messages,
        temperature=0.7,
        max_tokens=300,
    ):
        print(chunk, end="", flush=True)

    print("\n\n========== TESTS COMPLETED ==========")


if __name__ == "__main__":
    asyncio.run(main())