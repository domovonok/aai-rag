"""Pinned BGE encoder, run locally with ONNX Runtime. No remote model code."""
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
FILES = {
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "onnx/model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
}
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def model_file(cache: Path, name: str) -> Path:
    """Download a missing model file and verify its checksum even on cache hits."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / Path(name).name
    source = path
    if not path.exists():
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        print(f"Downloading {name}…", flush=True)
        source = path.with_suffix(".part")
        with urlopen(url, timeout=120) as response, source.open("wb") as out:
            copyfileobj(response, out)
    with source.open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != FILES[name]:
            raise ValueError(f"SHA-256 mismatch for {source}. Check the model revision.")
    if source != path:
        source.replace(path)
    return path


class Encoder:
    def __init__(self, cache: Path):
        """Load the tokenizer and prepare the ONNX model for CPU inference."""
        self.tokenizer = Tokenizer.from_file(str(model_file(cache, "tokenizer.json")))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.model = ort.InferenceSession(str(model_file(cache, "onnx/model.onnx")),
                                          opts, providers=["CPUExecutionProvider"])
        self.cls = self.tokenizer.token_to_id("[CLS]")
        self.sep = self.tokenizer.token_to_id("[SEP]")
        self.pad = self.tokenizer.token_to_id("[PAD]")

    def tokens(self, text: str) -> list[int]:
        """Return WordPiece IDs without CLS and SEP so chunks can be sized first."""
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def queries(self, questions: list[str]) -> np.ndarray:
        """Embed questions with the BGE search instruction used only for queries."""
        return self.encode([self.tokens(QUERY_PREFIX + q) for q in questions])

    def encode(self, sequences: list[list[int]]) -> np.ndarray:
        """Process up to 16 sequences at a time and return one unit vector per sequence."""
        # Keep WordPiece IDs intact at window boundaries, with no decode/re-tokenize.
        vectors = []
        for offset in range(0, len(sequences), 16):
            batch = sequences[offset:offset + 16]
            width = max(map(len, batch)) + 2
            if width > 512:
                raise ValueError("BGE input exceeds 512 tokens, including CLS and SEP.")
            ids = np.full((len(batch), width), self.pad, dtype=np.int64)
            # The attention mask marks real tokens, including CLS and SEP, with 1.
            mask = np.zeros_like(ids)
            for i, seq in enumerate(batch):
                ids[i, :len(seq) + 2] = [self.cls, *seq, self.sep]
                mask[i, :len(seq) + 2] = 1
            feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            hidden, = self.model.run(["last_hidden_state"], feeds)
            # The first token (CLS) represents the whole sequence after encoding.
            vectors.append(hidden[:, 0, :].copy())
        matrix = np.concatenate(vectors)
        # Unit-length vectors let us compute cosine similarity with a dot product.
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
