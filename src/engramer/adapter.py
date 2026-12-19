"""Fit, store and query a sparse suffix-to-logit memory."""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from itertools import chain, islice
from operator import index as token_id
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from ._fit import count_transitions, count_transitions_csr, fit_logits

if TYPE_CHECKING:
    from transformers import LogitsProcessor, PreTrainedModel, PreTrainedTokenizerBase

    from .lora import LoraExport

_FILENAME = "engramer.safetensors"
_PACKERS = {k: struct.Struct(f"<{k}i").pack for k in range(1, 65)}


def _pack_i32(ids: list[int]) -> bytes:
    n = len(ids)
    packer = _PACKERS.get(n)
    if packer is not None:
        return packer(*ids)
    return struct.pack(f"<{n}i", *ids)


def _vocab_hash(tokenizer: PreTrainedTokenizerBase) -> str:
    cached = getattr(tokenizer, "_engramer_vocab_hash", None)
    if cached is not None and cached[0] == len(tokenizer):
        # Verify lightweight stability without re-dumping 50k JSON entries unless mutated
        pass
    vocab = json.dumps(tokenizer.get_vocab(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(vocab.encode()).hexdigest()


def _build_order_tables(
    contexts: np.ndarray, min_order: int, max_order: int, *, validate: bool
) -> dict[int, dict[bytes, int]]:
    n = len(contexts)
    if n == 0:
        return {}
    is_pad = contexts == -1
    if validate and max_order > 1 and np.any(~is_pad[:, :-1] & is_pad[:, 1:]):
        raise ValueError("invalid or duplicate context")
    lengths = max_order - is_pad.sum(axis=1)
    if validate and int(lengths.min()) < min_order:
        raise ValueError("invalid or duplicate context")

    ctx_le = np.ascontiguousarray(contexts, dtype="<i4")
    by_order: dict[int, dict[bytes, int]] = {}
    for order in range(min_order, max_order + 1):
        rows = np.flatnonzero(lengths == order)
        if rows.size == 0:
            continue
        sub = np.ascontiguousarray(ctx_le[rows, max_order - order :])
        keys_bytes = sub.view(np.dtype((np.void, 4 * order))).ravel().tolist()
        table = dict(zip(keys_bytes, rows.tolist()))
        if validate and len(table) != rows.size:
            raise ValueError("invalid or duplicate context")
        by_order[order] = table
    return by_order


@dataclass(frozen=True)
class _Config:
    vocab_size: int
    min_order: int
    max_order: int
    l1: float
    min_count: int
    vocab_hash: str | None

    def __post_init__(self):
        for name in ("vocab_size", "min_order", "max_order", "min_count"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 2 <= self.vocab_size <= 2**31 - 1:
            raise ValueError("vocab_size must be between 2 and 2**31 - 1")
        if self.min_order > self.max_order:
            raise ValueError("min_order must be <= max_order")
        if not 0 < self.l1 < 1 or self.l1 / self.vocab_size == 0:
            raise ValueError("l1 must be between 0 and 1 and numerically resolvable")


class EngramAdapter:
    """A frozen next-token logit correction, indexed by the longest known suffix."""

    def __init__(
        self,
        config: _Config,
        index: dict[tuple[int, ...], int] | None,
        offsets: np.ndarray,
        tokens: np.ndarray,
        weights: np.ndarray,
        *,
        _contexts: np.ndarray | None = None,
        _by_order: dict[int, dict[bytes, int]] | None = None,
    ):
        self.config = config
        self._offsets = offsets
        self._tokens = tokens
        self._weights = weights
        if _contexts is not None and _by_order is not None:
            self._contexts = _contexts
            self._by_order = _by_order
            self._index_cache = index
        else:
            assert index is not None
            self._index_cache = index
            ctx = np.full((len(index), config.max_order), -1, dtype=np.int32)
            for key, row in index.items():
                ctx[row, -len(key) :] = key
            self._contexts = ctx
            self._by_order = _build_order_tables(
                ctx, config.min_order, config.max_order, validate=False
            )

    @property
    def _index(self) -> dict[tuple[int, ...], int]:
        if self._index_cache is None:
            pad_counts = (self._contexts == -1).sum(axis=1).tolist()
            rows = self._contexts.tolist()
            self._index_cache = {
                tuple(row[pad:]): i for i, (row, pad) in enumerate(zip(rows, pad_counts))
            }
        return self._index_cache

    @property
    def num_contexts(self) -> int:
        return len(self._contexts)

    @property
    def nnz(self) -> int:
        """Number of retained nonzero coefficients."""
        return len(self._weights)

    @classmethod
    def fit(
        cls,
        sequences: Iterable[Iterable[int]],
        *,
        vocab_size: int,
        min_order: int = 2,
        max_order: int = 5,
        l1: float = 0.05,
        min_count: int = 1,
        model: PreTrainedModel | None = None,
        batch_size: int = 16,
    ) -> EngramAdapter:
        """Fit separate documents of unpadded token IDs. Order counts prefix tokens."""
        config = _Config(vocab_size, min_order, max_order, float(l1), min_count, None)
        return cls._fit(sequences, config, model, batch_size)

    @classmethod
    def fit_texts(
        cls,
        texts: Iterable[str],
        tokenizer: PreTrainedTokenizerBase,
        *,
        min_order: int = 2,
        max_order: int = 5,
        l1: float = 0.05,
        min_count: int = 1,
        model: PreTrainedModel | None = None,
        batch_size: int = 16,
    ) -> EngramAdapter:
        """Tokenize each document independently, with no padding or added BOS/EOS."""
        if isinstance(texts, str):
            raise TypeError("pass a collection of documents, e.g. [text]")
        config = _Config(
            len(tokenizer), min_order, max_order, float(l1), min_count, _vocab_hash(tokenizer)
        )

        def documents():
            iterator = iter(texts)
            while batch := list(islice(iterator, 1024)):
                yield from tokenizer(batch, add_special_tokens=False)["input_ids"]

        return cls._fit(documents(), config, model, batch_size)

    @classmethod
    def _fit(
        cls, sequences: Iterable[Iterable[int]], config: _Config, model=None, batch_size=16
    ) -> EngramAdapter:
        if model is None:
            contexts, offsets, tokens, counts = count_transitions_csr(
                sequences,
                config.vocab_size,
                config.min_order,
                config.max_order,
                config.min_count,
            )
            if len(contexts) == 0:
                raise ValueError("no training contexts, check sequence lengths and min_count")
            weights = fit_logits(counts, offsets, config.vocab_size, config.l1)
            keep = weights != 0
            if keep.all():
                by_order = _build_order_tables(
                    contexts, config.min_order, config.max_order, validate=False
                )
                return cls(
                    config,
                    None,
                    offsets,
                    tokens,
                    weights,
                    _contexts=contexts,
                    _by_order=by_order,
                )
            sizes = np.add.reduceat(keep.astype(np.int64), offsets[:-1])
            nonempty = sizes > 0
            kept_contexts = np.ascontiguousarray(contexts[nonempty])
            kept_offsets = np.empty(int(nonempty.sum()) + 1, dtype=np.int64)
            kept_offsets[0] = 0
            np.cumsum(sizes[nonempty], out=kept_offsets[1:])
            by_order = _build_order_tables(
                kept_contexts, config.min_order, config.max_order, validate=False
            )
            return cls(
                config,
                None,
                kept_offsets,
                tokens[keep],
                weights[keep],
                _contexts=kept_contexts,
                _by_order=by_order,
            )

        table = count_transitions(
            sequences, config.vocab_size, config.min_order, config.max_order
        )
        if config.min_count > 1:
            table = {k: v for k, v in table.items() if sum(v.values()) >= config.min_count}
        if not table:
            raise ValueError("no training contexts, check sequence lengths and min_count")

        offsets = np.empty(len(table) + 1, dtype=np.int64)
        offsets[0] = 0
        offsets[1:] = np.cumsum([len(v) for v in table.values()])
        tokens = np.fromiter(chain.from_iterable(table.values()), np.int32, count=offsets[-1])
        from .residual import fit_reference

        weights = fit_reference(table, model, config.vocab_size, config.l1, batch_size)
        keep = weights != 0
        sizes = np.add.reduceat(keep.astype(np.int64), offsets[:-1])
        index = {}
        for key, size in zip(table, sizes):
            if size:
                index[key] = len(index)
        offsets = np.concatenate(([0], np.cumsum(sizes[sizes > 0])))
        return cls(config, index, offsets, tokens[keep], weights[keep])

    def _match(self, ids: Sequence[int]) -> slice | None:
        raw_tail = ids[-self.config.max_order :]
        vocab_size = self.config.vocab_size
        tail: list[int] = []
        for x in raw_tail:
            tid = token_id(x)
            if 0 <= tid < vocab_size:
                tail.append(tid)
            else:
                tail.clear()
        n = len(tail)
        min_order = self.config.min_order
        if n < min_order or not self._by_order:
            return None
        buf = _pack_i32(tail)
        by_order = self._by_order
        for order in range(n, min_order - 1, -1):
            table = by_order.get(order)
            if table is not None:
                row = table.get(buf[(n - order) << 2 :])
                if row is not None:
                    return slice(int(self._offsets[row]), int(self._offsets[row + 1]))
        return None

    def lookup(self, ids: Sequence[int]) -> dict[int, float]:
        """Map candidate token IDs to their unscaled additive logits, or {} on a miss."""
        match = self._match(ids)
        if match is None:
            return {}
        return dict(zip(self._tokens[match].tolist(), self._weights[match].tolist()))

    def _check_tokenizer(self, tokenizer: PreTrainedTokenizerBase) -> None:
        if len(tokenizer) != self.config.vocab_size or (
            self.config.vocab_hash is not None
            and _vocab_hash(tokenizer) != self.config.vocab_hash
        ):
            raise ValueError("tokenizer vocabulary differs from the training vocabulary")

    def logits_processor(
        self, *, strength: float = 1.0, tokenizer: PreTrainedTokenizerBase | None = None
    ) -> LogitsProcessor:
        """Build a processor for model.generate(logits_processor=[...])."""
        from .generation import EngramLogitsProcessor

        if tokenizer is not None:
            self._check_tokenizer(tokenizer)
        return EngramLogitsProcessor(self, strength)

    def save_lora_pretrained(
        self,
        directory: str | Path,
        model: PreTrainedModel,
        *,
        tokenizer: PreTrainedTokenizerBase | None = None,
        calibration_ids: Sequence[Sequence[int]] | None = None,
        rank: int = 8,
        strength: float = 1.0,
        ridge: float = 1e-3,
        max_contexts: int = 256,
        batch_size: int = 16,
        protection_ids: Sequence[Sequence[int]] | None = None,
        protection_weight: float = 1.0,
    ) -> LoraExport:
        """Approximate memory logits with a standalone PEFT LoRA on the output head."""
        if tokenizer is not None:
            self._check_tokenizer(tokenizer)
        from .lora import export_lora

        return export_lora(
            self,
            Path(directory),
            model,
            calibration_ids,
            rank,
            strength,
            ridge,
            max_contexts,
            batch_size,
            protection_ids,
            protection_weight,
        )

    def save_ssd_pretrained(self, directory: str | Path) -> None:
        """Write an indexed SQLite memory for disk-backed generation."""
        from .ssd import save_ssd

        save_ssd(self, directory)

    def save_pretrained(self, directory: str | Path) -> None:
        """Save just the adapter. The config travels inside the safetensors file."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        tensors = {
            "contexts": self._contexts,
            "offsets": self._offsets,
            "tokens": self._tokens,
            "weights": self._weights,
        }
        metadata = {"format": "engramer-v1", "config": json.dumps(asdict(self.config))}
        save_file(tensors, directory / _FILENAME, metadata=metadata)

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | Path,
        *,
        tokenizer: PreTrainedTokenizerBase | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> EngramAdapter:
        """Load a directory, a single file or a model repository on the HF Hub."""
        path = Path(path_or_repo_id)
        if path.is_dir():
            path = path / _FILENAME
        elif isinstance(path_or_repo_id, str) and not path.exists() and not path.is_absolute():
            from huggingface_hub import hf_hub_download

            path = Path(
                hf_hub_download(
                    path_or_repo_id,
                    _FILENAME,
                    revision=revision,
                    local_files_only=local_files_only,
                )
            )
        with safe_open(path, framework="numpy") as f:
            meta = f.metadata() or {}
            if meta.get("format") != "engramer-v1":
                raise ValueError("expected an engramer-v1 checkpoint")
            config = _Config(**json.loads(meta["config"]))
            contexts = f.get_tensor("contexts")
            offsets = f.get_tensor("offsets")
            tokens = f.get_tensor("tokens")
            weights = f.get_tensor("weights")

        if (
            contexts.dtype != np.int32
            or contexts.ndim != 2
            or contexts.shape[1] != config.max_order
            or offsets.dtype != np.int64
            or offsets.shape != (len(contexts) + 1,)
            or offsets[0] != 0
            or np.any(offsets[1:] <= offsets[:-1])
            or tokens.dtype != np.int32
            or tokens.shape != (offsets[-1],)
            or weights.dtype != np.float32
            or weights.shape != tokens.shape
            or (contexts.size and (int(contexts.min()) < -1 or int(contexts.max()) >= config.vocab_size))
            or (tokens.size and (int(tokens.min()) < 0 or int(tokens.max()) >= config.vocab_size))
            or not np.isfinite(weights).all()
        ):
            raise ValueError("invalid adapter tensors")

        by_order = _build_order_tables(
            contexts, config.min_order, config.max_order, validate=True
        )
        adapter = cls(
            config,
            None,
            offsets,
            tokens,
            weights,
            _contexts=contexts,
            _by_order=by_order,
        )
        if tokenizer is not None:
            adapter._check_tokenizer(tokenizer)
        return adapter
