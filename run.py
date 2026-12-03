from dotenv import load_dotenv

from models.registry import create_default_registry


load_dotenv()


def main():

    registry = create_default_registry()

    print("Available providers:")
    print(registry.available_providers())

    print("\nCreating Ollama provider...")

    provider = registry.create(
        name="ollama",
        model_name="llama3.2",
    )

    print(f"Provider created: {provider.__class__.__name__}")
    print(f"Model name: {provider.model_name}")

    print("\nCreating Groq provider...")

    groq = registry.create(
        name="groq",
        model_name="openai/gpt-oss-20b",
    )

    print(f"Provider created: {groq.__class__.__name__}")

    print("\nRegistry test completed successfully!")


if __name__ == "__main__":
    main()