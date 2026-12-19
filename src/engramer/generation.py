"""Transformers integration, imported only when requested."""

import math
from numbers import Integral

import torch
from transformers import LogitsProcessor

from .adapter import EngramAdapter


class EngramLogitsProcessor(LogitsProcessor):
    def __init__(self, adapter: EngramAdapter, strength: float):
        if not math.isfinite(strength) or strength < 0:
            raise ValueError("strength must be finite and non-negative")
        self.adapter = adapter
        self.strength = strength

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        if scores.size(-1) < self.adapter.config.vocab_size:
            raise ValueError("model output vocabulary is smaller than the adapter vocabulary")
        if self.strength == 0:
            return scores
        suffixes = input_ids[:, -self.adapter.config.max_order :].tolist()
        match_fn = getattr(self.adapter, "_match", None)
        if match_fn is not None and hasattr(self.adapter, "_tokens"):
            rows, tokens, deltas = [], [], []
            tok_arr = self.adapter._tokens
            wgt_arr = self.adapter._weights
            for row, sfx in enumerate(suffixes):
                sl = match_fn(sfx)
                if sl is not None:
                    n = sl.stop - sl.start
                    rows.extend([row] * n)
                    tokens.extend(tok_arr[sl].tolist())
                    deltas.extend(wgt_arr[sl].tolist())
            return self._apply_flat(rows, tokens, deltas, scores)
        return self._apply(map(self.adapter.lookup, suffixes), scores)

    def _apply_flat(self, rows, tokens, deltas, scores):
        if not rows:
            return scores
        result = scores.clone()
        base = scores[rows, tokens]
        adjusted = base + scores.new_tensor(deltas) * self.strength
        result[rows, tokens] = torch.where(torch.isfinite(adjusted), adjusted, base)
        return result

    def _apply(self, corrections, scores):
        rows, tokens, deltas = [], [], []
        for row, updates in enumerate(corrections):
            if updates:
                rows.extend([row] * len(updates))
                tokens.extend(updates)
                deltas.extend(updates.values())
        return self._apply_flat(rows, tokens, deltas, scores)


class PromptLogitsProcessor(EngramLogitsProcessor):
    """Exactly one routed correction. A rejected prompt always keeps the base scores."""

    def __init__(self, adapter, strength, width, updates):
        super().__init__(adapter, strength)
        self.width = width
        self.updates = updates

    def __call__(self, input_ids, scores):
        if input_ids.size(1) != self.width or not self.strength:
            return scores
        if scores.size(-1) < self.adapter.config.vocab_size:
            raise ValueError("model vocabulary is smaller than the memory vocabulary")
        return self._apply((self.updates.get(tuple(p), {}) for p in input_ids.tolist()), scores)


def _answers(answer_ids, count, vocab_size):
    """Freeze the ragged, owner-indexed paths. Never interpret a string as token IDs."""
    try:
        answers = []
        for row in answer_ids:
            if isinstance(row, torch.Tensor):
                row = row.tolist()
            if isinstance(row, (str, bytes)):
                raise TypeError
            ids = tuple(row)
            if not ids or any(
                not isinstance(t, Integral) or isinstance(t, bool) or not 0 <= t < vocab_size
                for t in ids
            ):
                raise ValueError("answer_ids must contain nonempty rows of valid token IDs")
            answers.append(tuple(map(int, ids)))
    except TypeError as exc:
        raise ValueError("answer_ids must be a sequence of token ID sequences") from exc
    if len(answers) != count:
        raise ValueError("answer_ids needs one row per canonical prompt")
    return answers


class ContinuationLogitsProcessor(EngramLogitsProcessor):
    """Bind a sparse path to each accepted prompt without mutating per-beam state."""

    def __init__(self, adapter, strength, input_ids, matches, canonical_ids, answer_ids):
        super().__init__(adapter, strength)
        answers = _answers(answer_ids, len(canonical_ids), adapter.config.vocab_size)
        self.width = input_ids.size(1)
        self.paths = {}
        by_owner = {None: ((), ())}
        for prompt, owner in zip(input_ids.tolist(), matches, strict=True):
            if owner not in by_owner:
                context = list(canonical_ids[owner])
                weights = []
                for token in answers[owner]:
                    weight = adapter.lookup(context).get(token, 0.0)
                    if weight <= 0 or not math.isfinite(weight):
                        break
                    weights.append(weight)
                    context.append(token)
                by_owner[owner] = (answers[owner][: len(weights)], tuple(weights))
            key = tuple(prompt)
            path = by_owner[owner]
            if self.paths.setdefault(key, path) != path:
                raise ValueError("identical model inputs must route to the same correction")
        self.max_steps = max(len(tokens) for tokens, _ in self.paths.values())

    def __call__(self, input_ids, scores):
        step = input_ids.size(1) - self.width
        if not self.strength or not 0 <= step < self.max_steps:
            return scores
        if scores.size(-1) < self.adapter.config.vocab_size:
            raise ValueError("model vocabulary is smaller than the memory vocabulary")
        # Slice prompt & generated continuation separately instead of converting huge contexts repeatedly
        prompts = input_ids[:, : self.width].tolist()
        gen = input_ids[:, self.width :].tolist() if step > 0 else None
        rows, tokens, deltas = [], [], []
        for row_idx, p in enumerate(prompts):
            ptoks, pwgts = self.paths.get(tuple(p), ((), ()))
            if step < len(ptoks) and (gen is None or tuple(gen[row_idx]) == ptoks[:step]):
                rows.append(row_idx)
                tokens.append(ptoks[step])
                deltas.append(pwgts[step])
        return self._apply_flat(rows, tokens, deltas, scores)
