"""
We'll build a token counter that helps ATLAS:
1. Estimate how many tokens a message contains.
2. Check whether a conversation fits within a model's context window.
3. Control how much retrieved document content enters an LLM prompt.
4. Avoid exceeding the model's input limits.
This will become particularly important when we build RAG.
"""

import tiktoken
from models.base import Message


class TokenCounter:

    def __init__(self,encoding_name: str = "cl100k_base",):
        try:
            self.encoding = tiktoken.get_encoding(encoding_name)

        except ValueError as exc:
            raise ValueError(f"Unknown tokenizer encoding: {encoding_name}") from exc

        self.encoding_name = encoding_name

    def count_text(self, text: str) -> int:

        tokens = self.encoding.encode(text)

        return len(tokens)

    def count_messages(self , messages: list[Message] ,) -> int:

        total_tokens = 0

        for message in messages:

            total_tokens += 4

            total_tokens += self.count_text(message["role"])

            total_tokens += self.count_text(message["content"])

        total_tokens += 2

        return total_tokens

    def fits_context( self , input_tokens: int , context_window: int , reserved_output_tokens: int = 1024,) -> bool:

        return (input_tokens + reserved_output_tokens<= context_window)

    def remaining_tokens(self , input_tokens: int , context_window: int , reserved_output_tokens: int = 1024,) -> int:

        return max(0, context_window - input_tokens - reserved_output_tokens,)