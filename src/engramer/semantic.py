"""Optional, scope-aware semantic routing. No neural gradients or model downloads at import."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from .gate import ConfidenceGate
from .projection import SemanticProjection, mine_hard_negatives
from .retrieval import PromptIndex, _split, _vectors

_FILE = "semantic_index.safetensors"
_NEGATION = (
    "not",
    "no",
    "never",
    "except",
    "without",
    "instead of",
    "other than",
    "excluding",
    "isn't",
    "don't",
    "ではなく",
    "じゃなく",
    "以外",
    "を除",
    "ではない",
    "でない",
    "ないで",
)
_FOCUS_PREFIX_RE = re.compile(r"^(?:not|ignore|skip|disregard)\b[^,:;.]*[,:;.]")
_FOCUS_EN_RE = re.compile(r"[,;]\s*(?:not|rather than|instead of)\b")
_FOCUS_JA_RE = re.compile(r"(?:ではなくて?|じゃなくて?|でなく|を除いて)[、, ]*")
_NON_ALNUM_ASCII_RE = re.compile(r"[^a-z0-9]+")


def _normalize(s: str) -> str:
    if s.isascii():
        return " ".join(s.lower().split())
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


@lru_cache(maxsize=512)
def _pattern(terms):
    if not terms:
        return None
    parts = []
    for word in terms:
        prefix = r"(?<![a-z])" if ("a" <= word[0] <= "z") else ""
        suffix = r"(?![a-z])" if ("a" <= word[-1] <= "z") else ""
        parts.append(prefix + re.escape(word) + suffix)
    return re.compile("|".join(parts))


_NEGATION_RE = _pattern(_NEGATION)


def _contains(text, terms):
    pat = _pattern(terms)
    return bool(pat is not None and pat.search(text))


@dataclass(frozen=True)
class Scope:
    """Domain terms for the expected subject, property and namespace."""

    entity: tuple[str, ...] = ()
    relation: tuple[str, ...] = ()
    namespace: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    mismatch_penalty: float = 0.0

    def __post_init__(self):
        if not 0 <= self.mismatch_penalty <= 1:
            raise ValueError("mismatch_penalty must lie in [0,1]")
        for field in ("entity", "relation", "namespace", "exclude", "conflicts"):
            values = getattr(self, field)
            if not isinstance(values, (list, tuple)) or any(
                not isinstance(t, str) or not t.strip() for t in values
            ):
                raise ValueError("scope fields need lists or tuples of nonempty strings")
            normed = tuple(dict.fromkeys(map(_normalize, values)))
            object.__setattr__(self, field, normed)
            object.__setattr__(self, f"_{field}_re", _pattern(normed))

    def features(self, text: str) -> tuple[float, float, float]:
        e_re = self._entity_re
        r_re = self._relation_re
        n_re = self._namespace_re
        return (
            0.5 if e_re is None else float(e_re.search(text) is not None),
            0.5 if r_re is None else float(r_re.search(text) is not None),
            0.5 if n_re is None else float(n_re.search(text) is not None),
        )

    def signature(self, text: str) -> tuple[float, float, float, float]:
        """Describe slot presence, not the answer or the identity of the positive row."""
        focus = _focus(text)
        c_re = self._conflicts_re
        return (
            *self.features(focus),
            0.0 if c_re is None else float(c_re.search(focus) is not None),
        )


def _focus(text: str) -> str:
    """Conservative split for common contrasts. The complete input is still embedded."""
    if (
        "," not in text
        and ";" not in text
        and "で" not in text
        and "じ" not in text
        and "を" not in text
        and not text.startswith(("not", "ignore", "skip", "disregard"))
    ):
        return text.strip()
    text = _FOCUS_PREFIX_RE.sub("", text)
    text = _FOCUS_EN_RE.split(text, maxsplit=1)[0]
    text = _FOCUS_JA_RE.split(text)[-1]
    return text.strip()


def _shingles(text: str) -> frozenset[str]:
    if text.isascii():
        s = _NON_ALNUM_ASCII_RE.sub("", text)
    else:
        s = "".join(c for c in text if c.isalnum())
    if not s:
        return frozenset()
    n = len(s)
    return frozenset(s[i : i + 2] for i in range(1 if n <= 1 else n - 1))


def _overlap(left: frozenset[str], right: frozenset[str]) -> float:
    total = len(left) + len(right)
    if total == 0:
        return 0.0
    return 2.0 * len(left & right) / total


class SemanticGate(ConfidenceGate):
    """L2-regularized logistic regression over interpretable retrieval features."""

    fields = (
        "intercept",
        "similarity",
        "raw_cosine",
        "owner_gap",
        "negative_cosine",
        "negative_gap",
        "log_prototypes",
        "lexical_dice",
        "prototype_variance",
        "entity",
        "relation",
        "namespace",
        "negation",
        "has_negative",
    )
    size = len(fields)
    filename = "semantic_gate.json"
    format_name = "engramer-semantic-gate-1"


class SemanticIndex(PromptIndex):
    """PromptIndex-compatible guarded router with a shared ridge projection."""

    @classmethod
    def fit(
        cls,
        prompts,
        tokenizer,
        *,
        encoder,
        aliases=None,
        negatives=(),
        negative_pool=(),
        hard_k=8,
        scopes=None,
        projection_pairs=None,
        ridge=0.1,
        project=True,
        preserve_canonical=False,
    ):
        if any(isinstance(a, str) for a in (prompts, negatives, negative_pool)):
            raise TypeError("expected sequences of prompts and negative examples")
        if type(hard_k) is not int or hard_k < 0:
            raise ValueError("hard_k must be a nonnegative integer")
        prompts = list(prompts)
        aliases = aliases or {}
        if any(isinstance(v, str) for v in aliases.values()):
            raise TypeError("each alias group must be a sequence of strings")
        aliases = {k: list(v) for k, v in aliases.items()}
        scopes = [Scope()] * len(prompts) if scopes is None else list(scopes)
        if len(scopes) != len(prompts) or not all(isinstance(s, Scope) for s in scopes):
            raise ValueError("supply one Scope per prompt")
        mandatory = list(dict.fromkeys(negatives))
        seen = set(mandatory)
        pool = [text for text in dict.fromkeys(negative_pool) if text not in seen]
        base = PromptIndex.fit(
            prompts, tokenizer, encoder=encoder, aliases=aliases, negatives=mandatory + pool
        )
        originals = [
            p for i, prompt in enumerate(prompts) for p in (prompt, *aliases.get(i, ()))
        ]
        forms = [_split(t)[1] for t in originals + mandatory + pool]
        selected = list(range(len(originals) + len(mandatory)))
        if hard_k:
            for rows in base._buckets.values():
                pos = [r for r in rows if base.owners[r] >= 0]
                neg = [r for r in rows if r >= len(forms) - len(pool)]
                if pos and neg:
                    ranked = mine_hard_negatives(base.vectors[pos], base.vectors[neg], k=hard_k)
                    selected.extend(neg[r] for r in ranked)

        projection = None
        if project:
            if projection_pairs is None:
                projection_pairs = [(a, i) for i, variants in aliases.items() for a in variants]
            pairs = {}
            for text, i in projection_pairs:
                if type(i) is not int or not 0 <= i < len(prompts):
                    raise ValueError("invalid owner in projection_pairs")
                key, words = _split(text)
                target_key, target = _split(prompts[i])
                if key != target_key or not words:
                    raise ValueError("projection pairs must preserve numeric identifiers")
                pairs[words, target] = None
            if pairs:
                source, target = zip(*pairs)
                x = _vectors(encoder, list(source))
                y = _vectors(encoder, list(target))
                projection = SemanticProjection.fit(x, y, ridge=ridge)
        return cls(
            base.token_ids,
            [base.keys[i] for i in selected],
            base.owners[selected],
            base.vectors[selected],
            base.vocab_hash,
            encoder,
            [forms[i] for i in selected],
            scopes,
            projection,
            [_normalize(t) for t in prompts] if preserve_canonical else None,
        )

    def __init__(
        self,
        token_ids,
        keys,
        owners,
        vectors,
        vocab_hash,
        encoder,
        forms,
        scopes,
        projection,
        canonical=None,
    ):
        super().__init__(token_ids, keys, owners, vectors, vocab_hash, encoder)
        self.canonical = canonical
        self.forms = forms
        self.scopes = scopes
        self.projection = projection
        self._projected = np.ascontiguousarray(
            projection(self.vectors) if projection is not None else self.vectors,
            dtype=np.float32,
        )
        self._lex = [_shingles(f) for f in forms]
        self._signatures = {}
        self._schema = {}
        if any(s.mismatch_penalty for s in scopes):
            for key, rows in self._buckets.items():
                schema = {scopes[owners[r]] for r in rows if owners[r] >= 0}
                if len(schema) == 1:
                    scope = schema.pop()
                    if scope.mismatch_penalty:
                        self._schema[key] = scope
                        self._signatures[key] = np.array(
                            [scope.signature(forms[i]) for i in rows], dtype=np.float32
                        )

        # Pre-pack per-bucket contiguous matrices and per-owner lexical sets
        self._sem_buckets = {}
        for key, rows in self._buckets.items():
            b_owners = np.ascontiguousarray(self.owners[rows])
            b_vecs = np.ascontiguousarray(self.vectors[rows])
            b_proj = np.ascontiguousarray(self._projected[rows])
            neg_mask = b_owners < 0
            has_neg = bool(neg_mask.any())
            owner_rows: dict[int, tuple[np.ndarray, list[frozenset[str]]]] = {}
            for local_i, r in enumerate(rows):
                ow = int(b_owners[local_i])
                if ow >= 0:
                    owner_rows.setdefault(ow, ([], []))[0].append(local_i)
                    owner_rows[ow][1].append(self._lex[r])
            owner_packed = {
                ow: (np.asarray(loc_idx, dtype=np.int64), lex_list)
                for ow, (loc_idx, lex_list) in owner_rows.items()
            }
            self._sem_buckets[key] = (
                b_owners,
                b_vecs,
                b_proj,
                neg_mask,
                has_neg,
                float(math.log1p(len(rows))),
                owner_packed,
            )

    def candidates(self, texts):
        """Return eligible owner and semantic gate features. A veto cannot be overridden."""
        if isinstance(texts, str):
            raise TypeError("pass a sequence of questions")
        queries = [_split(t) for t in texts]
        sem_buckets = self._sem_buckets
        unique = list(dict.fromkeys(w for key, w in queries if key in sem_buckets and w))
        if not unique:
            return [(None, None)] * len(queries)

        raw = _vectors(self.encoder, unique)
        projected = self.projection(raw) if self.projection is not None else raw
        word_to_idx = {w: i for i, w in enumerate(unique)}

        by_bucket: dict[tuple[str, ...], list[str]] = defaultdict(list)
        seen_kw: set[tuple[tuple[str, ...], str]] = set()
        for key, words in queries:
            if words and key in sem_buckets and (key, words) not in seen_kw:
                seen_kw.add((key, words))
                by_bucket[key].append(words)

        pair_cand: dict[tuple[tuple[str, ...], str], tuple[int | None, list[float] | None]] = {}
        has_proj = self.projection is not None

        for key, bucket_words in by_bucket.items():
            (
                b_owners,
                b_vecs,
                b_proj,
                neg_mask,
                has_neg,
                log_rows,
                owner_packed,
            ) = sem_buckets[key]
            w_indices = [word_to_idx[w] for w in bucket_words]
            q_raw = raw[w_indices]
            cos_mat = np.clip(b_vecs @ q_raw.T, -1.0, 1.0)
            if has_proj:
                q_proj = projected[w_indices]
                proj_mat = np.clip(b_proj @ q_proj.T, -1.0, 1.0)
                scores_mat = 0.25 * cos_mat + 0.75 * proj_mat
            else:
                scores_mat = cos_mat.copy()

            rule = self._schema.get(key)
            if rule is not None:
                sigs = np.array([rule.signature(w) for w in bucket_words], dtype=np.float32)
                # self._signatures[key] is [R, 4], sigs is [B, 4] -> errors [R, B]
                errors = np.abs(self._signatures[key][:, None, :] - sigs[None, :, :]).sum(axis=2)
                scores_mat = np.maximum(-1.0, scores_mat - rule.mismatch_penalty * errors)

            best_rows = scores_mat.argmax(axis=0)
            has_neg_f = float(has_neg)

            for col, words in enumerate(bucket_words):
                scores = scores_mat[:, col]
                best = int(best_rows[col])
                owner = int(b_owners[best])
                top = float(scores[best])
                if owner < 0 or top <= 0.0:
                    pair_cand[(key, words)] = (None, None)
                    continue
                other = scores[b_owners != owner]
                gap = top - (float(other.max()) if other.size else -1.0)
                if gap <= 1e-7:
                    pair_cand[(key, words)] = (None, None)
                    continue

                scope = self.scopes[owner]
                if (scope._exclude_re is not None and scope._exclude_re.search(words)) or (
                    scope._conflicts_re is not None
                    and scope._conflicts_re.search(_focus(words))
                ):
                    pair_cand[(key, words)] = (None, None)
                    continue

                neg_top = float(scores[neg_mask].max()) if has_neg else -1.0
                mine_idx, mine_lex = owner_packed[owner]
                lex = _shingles(words)
                overlap = max(_overlap(lex, proto_lex) for proto_lex in mine_lex)
                mine_scores = scores[mine_idx]
                proto_var = 0.0 if mine_scores.size <= 1 else float(np.var(mine_scores))

                features = [
                    1.0,
                    top,
                    float(cos_mat[best, col]),
                    gap,
                    neg_top,
                    top - neg_top,
                    log_rows,
                    overlap,
                    proto_var,
                    *scope.features(words),
                    float(_NEGATION_RE is not None and _NEGATION_RE.search(words) is not None),
                    has_neg_f,
                ]
                pair_cand[(key, words)] = (owner, features)

        return [
            pair_cand.get((key, words), (None, None)) if words else (None, None)
            for key, words in queries
        ]

    def _trusted(self, text, owner):
        return self.canonical is not None and self.canonical[owner] == _normalize(text)

    def match_many(self, texts, *, threshold=0.73, margin=0.05, gate=None):
        if not 0 <= threshold <= 1 or not 0 <= margin <= 2:
            raise ValueError("invalid threshold or margin")
        if gate is not None and not isinstance(gate, SemanticGate):
            raise TypeError("SemanticIndex requires a SemanticGate")
        if isinstance(texts, str):
            raise TypeError("pass a sequence of questions")
        texts = list(texts)
        cands = self.candidates(texts)
        n = len(texts)
        result: list[int | None] = [None] * n

        if gate is None:
            for i, (text, (owner, f)) in enumerate(zip(texts, cands, strict=True)):
                if owner is None:
                    continue
                if self._trusted(text, owner) or (f[1] >= threshold and f[3] > margin):
                    result[i] = owner
            return result

        to_score_idx: list[int] = []
        to_score_feats: list[list[float]] = []
        for i, (text, (owner, f)) in enumerate(zip(texts, cands, strict=True)):
            if owner is None:
                continue
            if self._trusted(text, owner):
                result[i] = owner
            else:
                to_score_idx.append(i)
                to_score_feats.append(f)

        if to_score_idx:
            probs = gate.probabilities(to_score_feats)
            thr = gate.threshold
            for i, p in zip(to_score_idx, probs.tolist()):
                if p >= thr:
                    result[i] = cands[i][0]
        return result

    def save_pretrained(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": "engramer-semantic-1",
            "tokens": json.dumps(self.token_ids),
            "keys": json.dumps(self.keys),
            "vocab_hash": self.vocab_hash,
            "encoder": getattr(self.encoder, "fingerprint", "custom"),
            "forms": json.dumps(self.forms, ensure_ascii=False),
            "canonical": json.dumps(self.canonical, ensure_ascii=False),
            "scopes": json.dumps([asdict(s) for s in self.scopes], ensure_ascii=False),
        }
        tensors = {"owners": self.owners, "vectors": self.vectors}
        if self.projection is not None:
            tensors["projection"] = self.projection.matrix
        save_file(tensors, path / _FILE, metadata=meta)

    @classmethod
    def from_pretrained(cls, directory, *, tokenizer, encoder):
        with safe_open(Path(directory) / _FILE, framework="numpy") as f:
            meta = f.metadata() or {}
            if meta.get("format") != "engramer-semantic-1":
                raise ValueError("invalid semantic index")
            if meta.get("encoder") != getattr(encoder, "fingerprint", "custom"):
                raise ValueError("index requires the same encoder")
            owners, vectors = f.get_tensor("owners"), f.get_tensor("vectors")
            projection = (
                SemanticProjection(f.get_tensor("projection"))
                if "projection" in list(f.keys())
                else None
            )
        keys = [tuple(key) for key in json.loads(meta["keys"])]
        ids = json.loads(meta["tokens"])
        forms = json.loads(meta["forms"])
        scopes = [Scope(**s) for s in json.loads(meta["scopes"])]
        valid_owners = False
        if owners.dtype == np.int64 and owners.shape == (len(keys),) and len(keys) > 0:
            omin, omax = int(owners.min()), int(owners.max())
            if omin >= -1 and omax < len(ids) and len(ids) > 0:
                seen = np.zeros(len(ids), dtype=bool)
                seen[owners[owners >= 0]] = True
                valid_owners = bool(seen.all())
        if (
            not ids
            or not keys
            or len(forms) != len(keys)
            or len(scopes) != len(ids)
            or any(not isinstance(w, str) or not w for w in forms)
            or any(not isinstance(k, str) for key in keys for k in key)
            or not valid_owners
            or vectors.ndim != 2
            or len(vectors) != len(keys)
            or not vectors.shape[1]
            or vectors.dtype != np.float32
            or not np.isfinite(vectors).all()
            or any(
                not row or any(type(i) is not int or not 0 <= i < len(tokenizer) for i in row)
                for row in ids
            )
        ):
            raise ValueError("invalid semantic index data")
        by_owner = {}
        for owner, key in zip(owners.tolist(), keys, strict=True):
            if owner >= 0 and by_owner.setdefault(owner, key) != key:
                raise ValueError("inconsistent numeric keys for owner")
        canonical = json.loads(meta.get("canonical", "null"))
        if canonical is not None and (
            not isinstance(canonical, list)
            or len(canonical) != len(ids)
            or any(
                not isinstance(t, str) or _split(t)[0] != by_owner[i]
                for i, t in enumerate(canonical)
            )
        ):
            raise ValueError("invalid canonical prompts")
        result = cls(
            ids,
            keys,
            owners,
            vectors,
            meta["vocab_hash"],
            encoder,
            forms,
            scopes,
            projection,
            canonical,
        )
        result._check(tokenizer)
        return result
