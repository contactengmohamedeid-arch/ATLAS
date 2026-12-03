import json
from pathlib import Path


class Vocabulary:
    def __init__(self):    # Initializes special token <unk>
        self.token_to_id = {"<unk>": 0}
        self.id_to_token = {0: "<unk>"}


    def build(self, tokens):    # Creates the vocabulary
        for token in tokens:
            if token not in self.token_to_id:
                token_id = len(self.token_to_id)

                self.token_to_id[token] = token_id
                self.id_to_token[token_id] = token


    def encode(self, tokens):    # Converts tokens into IDs
        return [self.token_to_id.get(token, self.token_to_id["<unk>"])for token in tokens]


    def decode(self, token_ids):    # Converts IDs into tokens
        return [self.id_to_token.get(token_id, "<unk>")for token_id in token_ids]


    def save(self, filepath):    # Saves vocabulary as JSON
        data = {"token_to_id": self.token_to_id}

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with filepath.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)


    @classmethod
    def load(cls, filepath):    # Loads vocabulary from JSON
        filepath = Path(filepath)

        with filepath.open("r", encoding="utf-8") as file:
            data = json.load(file)

        vocab = cls()

        vocab.token_to_id = data["token_to_id"]
        vocab.token_to_id = {
            token: int(token_id)
            for token, token_id in vocab.token_to_id.items()
        }

        vocab.id_to_token = {
            token_id: token
            for token, token_id in vocab.token_to_id.items()
        }

        return vocab