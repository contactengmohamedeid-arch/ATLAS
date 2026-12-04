from models.token_counter import TokenCounter


def main():

    counter = TokenCounter(
        encoding_name="cl100k_base"
    )

    text = "Retrieval-Augmented Generation helps LLMs use external knowledge."

    text_tokens = counter.count_text(text)

    messages = [
        {
            "role": "system",
            "content": "You are an AI research assistant."
        },
        {
            "role": "user",
            "content": "Explain how RAG works."
        }
    ]

    message_tokens = counter.count_messages(messages)

    print("========== TOKEN COUNTER TEST ==========")

    print(f"\nText: {text}")
    print(f"Text tokens: {text_tokens}")

    print(f"\nMessage tokens: {message_tokens}")

    context_window = 8192
    reserved_output = 1024

    fits = counter.fits_context(
        input_tokens=message_tokens,
        context_window=context_window,
        reserved_output_tokens=reserved_output,
    )

    remaining = counter.remaining_tokens(
        input_tokens=message_tokens,
        context_window=context_window,
        reserved_output_tokens=reserved_output,
    )

    print(f"\nFits context: {fits}")
    print(f"Remaining tokens: {remaining}")

    print("\n========== TEST COMPLETED ==========")


if __name__ == "__main__":
    main()