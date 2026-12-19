"""Route a paraphrased prompt to its original suffix without changing the LM input."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from .adapter import _vocab_hash

_NUMBERS = re.compile(r"\d+(?:[.,]\d+)*")
_ASCII_DIGIT = re.compile(r"\d")
_FILE = "prompt_index.safetensors"


def _split(text: str):
    """Keep leading zeros and number order. Compare the remaining words separately."""
    if text.isascii():
        normalized = text.lower()
    else:
        normalized = unicodedata.normalize("NFKC", text).casefold()
    if not _ASCII_DIGIT.search(normalized):
        return (), " ".join(normalized.split())
    return tuple(_NUMBERS.findall(normalized)), " ".join(_NUMBERS.sub(" ", normalized).split())


def _vectors(encoder, texts):
    vectors = np.asarray(encoder(texts), dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(texts):
        raise ValueError("encoder must return a matrix with one row per text")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(lengths).all():
        raise ValueError("non-finite embeddings")
    return vectors / np.maximum(lengths, 1e-12)


class MiniLMEncoder:
    """Frozen multilingual sentence encoder. Loading is explicit and outside fit()."""

    name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    revision = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
    fingerprint = f"{name}@{revision}"

    def __init__(self, device="cpu", *, local_files_only=False):
        from transformers import AutoModel, AutoTokenizer

        opts = {"revision": self.revision, "local_files_only": local_files_only}
        self.tokenizer = AutoTokenizer.from_pretrained(self.name, **opts)
        self.model = AutoModel.from_pretrained(self.name, use_safetensors=True, **opts)
        self.model.to(device).eval()

    def __call__(self, texts):
        import torch

        # Sort by length to minimize attention padding waste across batches, then restore order
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_texts = [texts[i] for i in order]
        pooled = []
        with torch.inference_mode():
            for start in range(0, len(sorted_texts), 64):
                inputs = self.tokenizer(
                    sorted_texts[start : start + 64], padding=True, return_tensors="pt"
                )
                if inputs.input_ids.size(1) > 128:
                    raise ValueError("use standalone questions up to 128 encoder tokens")
                inputs = inputs.to(self.model.device)
                hidden = self.model(**inputs).last_hidden_state
                mask = inputs.attention_mask.unsqueeze(-1)
                pooled.append(((hidden * mask).sum(1) / mask.sum(1)).float().cpu().numpy())
        stacked = np.concatenate(pooled)
        inv = np.empty(len(order), dtype=np.int64)
        inv[order] = np.arange(len(order), dtype=np.int64)
        return stacked[inv]


class PromptIndex:
    """Query-only sidecar. One accepted match selects one existing memory row."""

    def __init__(self, token_ids, keys, owners, vectors, vocab_hash, encoder):
        self.token_ids = token_ids
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.keys = keys
        self.owners = np.ascontiguousarray(owners, dtype=np.int64)
        self.vocab_hash = vocab_hash
        self.encoder = encoder
        self._buckets = defaultdict(list)
        for row, key in enumerate(keys):
            self._buckets[key].append(row)
        # Pre-pack contiguous per-bucket owners & vector matrices to eliminate fancy-indexing copies
        self._packed_buckets = {
            key: (
                np.ascontiguousarray(self.owners[rows]),
                np.ascontiguousarray(self.vectors[rows]),
                float(math.log1p(len(rows))),
            )
            for key, rows in self._buckets.items()
        }

    @classmethod
    def fit(cls, prompts, tokenizer, *, encoder, aliases=None, negatives=()):
        """Index canonical prompts without answers."""
        if isinstance(prompts, str):
            raise TypeError("expected a sequence of prompts")
        prompts = list(prompts)
        aliases = aliases or {}
        if not prompts or any(i not in range(len(prompts)) for i in aliases):
            raise ValueError("supply prompts and valid alias indices")
        token_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        keys, owners, forms = [], [], []
        for i, prompt in enumerate(prompts):
            key, _ = _split(prompt)
            extra = aliases.get(i, ())
            if isinstance(extra, str):
                raise TypeError("each alias group must be a sequence of strings")
            for variant in (prompt, *extra):
                numbers, words = _split(variant)
                if numbers != key or not words:
                    raise ValueError(
                        "each prompt needs words and aliases must preserve numbers"
                    )
                keys.append(key)
                owners.append(i)
                forms.append(words)
        if isinstance(negatives, str):
            raise TypeError("negatives must be a sequence of queries")
        for negative in negatives:
            numbers, words = _split(negative)
            if not words:
                raise ValueError("each negative example needs words")
            keys.append(numbers)
            owners.append(-1)
            forms.append(words)
        unique = list(dict.fromkeys(forms))
        pos = {form: i for i, form in enumerate(unique)}
        vectors = _vectors(encoder, unique)[[pos[f] for f in forms]]
        return cls(
            token_ids,
            keys,
            np.array(owners, dtype=np.int64),
            vectors,
            _vocab_hash(tokenizer),
            encoder,
        )

    def match_many(self, texts, *, threshold=0.73, margin=0.05, gate=None):
        """Return a canonical prompt index or None for each query."""
        if not 0 <= threshold <= 1 or not 0 <= margin <= 2:
            raise ValueError("expected threshold in [0,1] and margin in [0,2]")
        if gate is not None:
            cands = self.candidates(texts)
            valid_idx = [i for i, (w, _) in enumerate(cands) if w is not None]
            out = [None] * len(cands)
            if valid_idx:
                probs = gate.probabilities([cands[i][1] for i in valid_idx])
                thr = gate.threshold
                for i, p in zip(valid_idx, probs.tolist()):
                    if p >= thr:
                        out[i] = cands[i][0]
            return out

        queries = [_split(text) for text in texts]
        packed = self._packed_buckets
        unique = list(dict.fromkeys(w for k, w in queries if k in packed and w))
        if not unique:
            return [None] * len(queries)
        enc_mat = _vectors(self.encoder, unique)
        word_to_idx = {w: i for i, w in enumerate(unique)}

        # Group unique (key, words) pairs by bucket key for batched BLAS SGEMM
        by_bucket: dict[tuple[str, ...], list[str]] = defaultdict(list)
        seen_kw: set[tuple[tuple[str, ...], str]] = set()
        for key, words in queries:
            if words and key in packed and (key, words) not in seen_kw:
                seen_kw.add((key, words))
                by_bucket[key].append(words)

        pair_match: dict[tuple[tuple[str, ...], str], int | None] = {}
        for key, bucket_words in by_bucket.items():
            owners, vecs, _ = packed[key]
            q_mat = enc_mat[[word_to_idx[w] for w in bucket_words]]
            scores_mat = vecs @ q_mat.T  # [R, B]
            best_rows = scores_mat.argmax(axis=0)
            for col, w in enumerate(bucket_words):
                scores = scores_mat[:, col]
                best = int(best_rows[col])
                top = min(float(scores[best]), 1.0)
                winner = int(owners[best])
                if winner < 0 or top < threshold or top <= 0:
                    pair_match[(key, w)] = None
                    continue
                other = scores[owners != winner]
                ambiguous = other.size and top - float(other.max()) <= margin
                pair_match[(key, w)] = None if ambiguous else winner

        return [pair_match.get((key, words)) if words else None for key, words in queries]

    def candidates(self, texts):
        """Return eligible owner and [bias, similarity, gap, competitor, log-count]."""
        queries = [_split(text) for text in texts]
        packed = self._packed_buckets
        unique = list(dict.fromkeys(w for k, w in queries if k in packed and w))
        if not unique:
            return [(None, None)] * len(queries)
        enc_mat = _vectors(self.encoder, unique)
        word_to_idx = {w: i for i, w in enumerate(unique)}

        by_bucket: dict[tuple[str, ...], list[str]] = defaultdict(list)
        seen_kw: set[tuple[tuple[str, ...], str]] = set()
        for key, words in queries:
            if words and key in packed and (key, words) not in seen_kw:
                seen_kw.add((key, words))
                by_bucket[key].append(words)

        pair_cand: dict[tuple[tuple[str, ...], str], tuple[int | None, list[float] | None]] = {}
        for key, bucket_words in by_bucket.items():
            owners, vecs, log_cnt = packed[key]
            q_mat = enc_mat[[word_to_idx[w] for w in bucket_words]]
            scores_mat = np.clip(vecs @ q_mat.T, -1.0, 1.0)
            best_rows = scores_mat.argmax(axis=0)
            for col, w in enumerate(bucket_words):
                scores = scores_mat[:, col]
                best = int(best_rows[col])
                winner, top = int(owners[best]), float(scores[best])
                other = scores[owners != winner]
                competitor = float(other.max()) if other.size else -1.0
                gap = top - competitor
                if winner < 0 or top <= 0 or gap <= 1e-7:
                    pair_cand[(key, w)] = (None, None)
                else:
                    pair_cand[(key, w)] = (winner, [1.0, top, gap, competitor, log_cnt])

        return [
            pair_cand.get((key, words), (None, None)) if words else (None, None)
            for key, words in queries
        ]

    def match(self, text, **kwargs):
        return self.match_many([text], **kwargs)[0]

    def _check(self, tokenizer):
        if _vocab_hash(tokenizer) != self.vocab_hash:
            raise ValueError("tokenizer vocabulary differs from the prompt index")

    def logits_processor(
        self,
        adapter,
        input_ids,
        *,
        tokenizer,
        texts=None,
        strength=1.0,
        threshold=0.73,
        margin=0.05,
        gate=None,
        answer_ids=None,
    ):
        """Bind to one input batch, correcting only the first token by default."""
        from .generation import ContinuationLogitsProcessor, PromptLogitsProcessor

        self._check(tokenizer)
        if adapter.config.vocab_size != len(tokenizer) or (
            adapter.config.vocab_hash is not None
            and adapter.config.vocab_hash != self.vocab_hash
        ):
            raise ValueError("adapter and index vocabularies differ")
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("expected a nonempty [batch, length] input_ids tensor")
        if texts is None:
            texts = tokenizer.batch_decode(input_ids, skip_special_tokens=True)
        if isinstance(texts, str) or len(texts) != len(input_ids):
            raise ValueError("supply one query text per prompt")
        matches = self.match_many(texts, threshold=threshold, margin=margin, gate=gate)
        if answer_ids is not None:
            return ContinuationLogitsProcessor(
                adapter, strength, input_ids, matches, self.token_ids, answer_ids
            )
        updates = {}
        for prompt, match in zip(input_ids.tolist(), matches):
            key = tuple(prompt)
            delta = {} if match is None else adapter.lookup(self.token_ids[match])
            if key in updates and updates[key] != delta:
                raise ValueError("identical model inputs must route to the same correction")
            updates[key] = delta
        return PromptLogitsProcessor(adapter, strength, input_ids.size(1), updates)

    def save_pretrained(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": "engramer-prompts-v1",
            "tokens": json.dumps(self.token_ids),
            "keys": json.dumps(self.keys),
            "vocab_hash": self.vocab_hash,
            "encoder": getattr(self.encoder, "fingerprint", "custom"),
        }
        save_file(
            {"owners": self.owners, "vectors": self.vectors}, directory / _FILE, metadata=meta
        )

    @classmethod
    def from_pretrained(cls, directory, *, tokenizer, encoder):
        """Reload locally without fetching or executing a model named by the checkpoint."""
        with safe_open(Path(directory) / _FILE, framework="numpy") as f:
            meta = f.metadata() or {}
            if meta.get("format") != "engramer-prompts-v1":
                raise ValueError("unrecognized prompt index")
            if meta["encoder"] != getattr(encoder, "fingerprint", "custom"):
                raise ValueError("index requires the same encoder")
            owners, vectors = f.get_tensor("owners"), f.get_tensor("vectors")
        keys = [tuple(key) for key in json.loads(meta["keys"])]
        ids = json.loads(meta["tokens"])
        vocab_size = len(tokenizer)
        if (
            not keys
            or owners.dtype != np.int64
            or owners.shape != (len(keys),)
            or vectors.ndim != 2
            or len(vectors) != len(keys)
            or not np.isfinite(vectors).all()
            or int(owners.min()) < -1
            or int(owners.max()) >= len(ids)
            or any(
                not tokens or any(type(i) is not int or not 0 <= i < vocab_size for i in tokens)
                for tokens in ids
            )
        ):
            raise ValueError("invalid prompt index")
        result = cls(ids, keys, owners, vectors, meta["vocab_hash"], encoder)
        result._check(tokenizer)
        return result
