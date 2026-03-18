"""NanoGuard tokenizer — loads bundled BPE tokenizer."""

import importlib.resources
import pickle

BOS_TOKEN = "<|reserved_0|>"
PAD_TOKEN = "<|reserved_1|>"


class Tokenizer:
    def __init__(self, enc):
        self.enc = enc
        self.bos_token_id = enc.encode_single_token(BOS_TOKEN)
        self.pad_token_id = enc.encode_single_token(PAD_TOKEN)

    @classmethod
    def from_bundled(cls):
        """Load tokenizer from bundled package assets."""
        ref = importlib.resources.files("nanoguard.assets").joinpath("tokenizer.pkl")
        with importlib.resources.as_file(ref) as path:
            with open(path, "rb") as f:
                enc = pickle.load(f)
        return cls(enc)

    def get_vocab_size(self):
        return self.enc.n_vocab

    def encode(self, text: str, max_length: int = 512) -> list[int]:
        """Encode text with BOS prefix, truncate to max_length."""
        ids = [self.bos_token_id] + self.enc.encode_ordinary(text)
        if len(ids) > max_length:
            ids = ids[:max_length]
        return ids
