"""
Here i will use BPE from Open AI Tiktoken 
Git hub REPO : https://github.com/openai/tiktoken 
"""

from collections import Counter

from foundation_model.tokenizer.vocab import Vocabulary


class BPETokenizer:
    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.vocab = Vocabulary()
        self.merges = []

    @staticmethod
    def get_stats(words):
        pairs = Counter()

        for word, frequency in words.items():
            symbols = word.split()

            for pair in zip(symbols, symbols[1:]):
                pairs[pair] += frequency

        return pairs

    @staticmethod
    def merge_pair(pair, words):
        merged_words = {}

        bigram = " ".join(pair)
        replacement = "".join(pair)

        for word, frequency in words.items():
            new_word = word.replace(bigram, replacement)
            merged_words[new_word] = frequency

        return merged_words

    def train(self, text):
        if not text:
            raise ValueError("Training text cannot be empty.")

        words = Counter(text.split())

        words = {
            " ".join(list(word)): frequency
            for word, frequency in words.items()
        }

        initial_symbols = set()

        for word in words:
            initial_symbols.update(word.split())

        self.vocab = Vocabulary()
        self.vocab.build(sorted(initial_symbols))

        while len(self.vocab.token_to_id) < self.vocab_size:
            pairs = self.get_stats(words)

            if not pairs:
                break

            best_pair = pairs.most_common(1)[0][0]

            words = self.merge_pair(best_pair, words)

            merged_token = "".join(best_pair)

            self.merges.append(best_pair)

            if merged_token not in self.vocab.token_to_id:
                self.vocab.build([merged_token])

        return self

    def encode(self, text):
        encoded = []

        for word in text.split():
            tokens = list(word)

            for pair in self.merges:
                merged = "".join(pair)
                i = 0

                while i < len(tokens) - 1:
                    if tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                        tokens[i:i + 2] = [merged]
                    else:
                        i += 1

            encoded.extend(
                self.vocab.encode(tokens)
            )

        return encoded

    def decode(self, token_ids):
        tokens = self.vocab.decode(token_ids)
        return " ".join(tokens)
