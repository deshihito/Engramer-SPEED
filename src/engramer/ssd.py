"""Read-only on-disk suffix lookup with bounded SQLite page cache."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import struct
from dataclasses import asdict
from operator import index, itemgetter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ._fit import count_transitions_csr, fit_logits
from .adapter import EngramAdapter, _Config, _vocab_hash

_FILE = "engramer.sqlite3"
_PACKERS = {k: struct.Struct(f"<{k}i").pack for k in range(1, 65)}
_UNPACK_I = {k: struct.Struct(f"<{k}i").unpack for k in range(1, 33)}
_UNPACK_F = {k: struct.Struct(f"<{k}f").unpack for k in range(1, 33)}
_SQL_BACKOFF = {
    m: (
        "SELECT tokens, weights FROM memory WHERE key=?"
        if m == 1
        else f"SELECT tokens, weights FROM memory WHERE key IN ({','.join('?' * m)}) ORDER BY length(key) DESC LIMIT 1"
    )
    for m in range(1, 33)
}


def _key(ids):
    if isinstance(ids, (list, tuple)):
        n = len(ids)
        packer = _PACKERS.get(n)
        if packer is not None:
            return packer(*ids)
    return np.asarray(ids, dtype="<i4").tobytes()


def save_ssd(adapter, directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path, delete=False) as temporary:
        tmp = temporary.name
    try:
        db = sqlite3.connect(tmp)
        try:
            db.execute("PRAGMA synchronous=OFF")
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute("PRAGMA cache_size=-32768")

            contexts = getattr(adapter, "_contexts", None)
            offsets = adapter._offsets.tolist()
            tok_le = np.ascontiguousarray(adapter._tokens, dtype="<i4")
            wgt_le = np.ascontiguousarray(adapter._weights, dtype="<f4")
            tok_mv = memoryview(tok_le).cast("B")
            wgt_mv = memoryview(wgt_le).cast("B")

            records = []
            if contexts is not None:
                ctx_le = np.ascontiguousarray(contexts, dtype="<i4")
                ctx_mv = memoryview(ctx_le).cast("B")
                max_ord = adapter.config.max_order
                row_bytes = max_ord * 4
                pad_counts = (contexts == -1).sum(axis=1).tolist()
                for row, pad in enumerate(pad_counts):
                    k_start = row * row_bytes + pad * 4
                    k_end = (row + 1) * row_bytes
                    s4 = offsets[row] * 4
                    e4 = offsets[row + 1] * 4
                    records.append(
                        (
                            bytes(ctx_mv[k_start:k_end]),
                            bytes(tok_mv[s4:e4]),
                            bytes(wgt_mv[s4:e4]),
                        )
                    )
            else:
                for key, row in adapter._index.items():
                    s4 = offsets[row] * 4
                    e4 = offsets[row + 1] * 4
                    records.append((_key(key), bytes(tok_mv[s4:e4]), bytes(wgt_mv[s4:e4])))

            # Pre-sorting by primary key blob eliminates B-tree page splits on WITHOUT ROWID insert
            records.sort(key=itemgetter(0))

            with db:
                db.execute(
                    "CREATE TABLE memory (key BLOB PRIMARY KEY, tokens BLOB NOT NULL, weights BLOB NOT NULL) WITHOUT ROWID"
                )
                db.execute("CREATE TABLE metadata (config TEXT, contexts INTEGER, nnz INTEGER)")
                db.execute(
                    "INSERT INTO metadata VALUES (?, ?, ?)",
                    (json.dumps(asdict(adapter.config)), adapter.num_contexts, adapter.nnz),
                )
                db.executemany("INSERT INTO memory VALUES (?, ?, ?)", records)
        finally:
            db.close()
        os.replace(tmp, path / _FILE)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class SSDMemory:
    """Local read-only memory; one connection per worker, close when finished."""

    def __init__(self, directory, *, tokenizer=None, cache_mib=8):
        if type(cache_mib) is not int or cache_mib < 1:
            raise ValueError("cache_mib must be a positive integer")
        path = (Path(directory) / _FILE).resolve()
        self._db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        try:
            self._db.execute(f"PRAGMA cache_size={-1024 * cache_mib}")
            self._db.execute("PRAGMA mmap_size=0")
            self._db.execute("PRAGMA trusted_schema=OFF")
            config, self.num_contexts, self.nnz = self._db.execute(
                "SELECT config, contexts, nnz FROM metadata"
            ).fetchone()
            self.config = _Config(**json.loads(config))
            if tokenizer is not None:
                self._check_tokenizer(tokenizer)
        except BaseException:
            self.close()
            raise

    _check_tokenizer = EngramAdapter._check_tokenizer
    logits_processor = EngramAdapter.logits_processor

    @classmethod
    def from_pretrained(cls, directory, **kwargs):
        return cls(directory, **kwargs)

    def lookup(self, ids):
        raw_tail = ids[-self.config.max_order :]
        vocab_size = self.config.vocab_size
        tail: list[int] = []
        for x in raw_tail:
            tid = index(x)
            if 0 <= tid < vocab_size:
                tail.append(tid)
            else:
                tail.clear()
        n = len(tail)
        min_order = self.config.min_order
        if n < min_order:
            return {}

        buf = _key(tail)
        m = n - min_order + 1
        if m == 1:
            row = self._db.execute(_SQL_BACKOFF[1], (buf,)).fetchone()
        else:
            sql = _SQL_BACKOFF.get(m)
            if sql is None:
                sql = f"SELECT tokens, weights FROM memory WHERE key IN ({','.join('?' * m)}) ORDER BY length(key) DESC LIMIT 1"
            params = tuple(buf[(n - order) << 2 :] for order in range(n, min_order - 1, -1))
            row = self._db.execute(sql, params).fetchone()

        if row is None:
            return {}

        tb, wb = row
        nb = len(tb)
        if nb != len(wb) or (nb & 3) != 0:
            raise ValueError("invalid SSD memory row")
        k = nb >> 2
        if 1 <= k <= 32:
            toks = _UNPACK_I[k](tb)
            wgts = _UNPACK_F[k](wb)
            for t, w in zip(toks, wgts):
                if not (0 <= t < vocab_size and math.isfinite(w)):
                    raise ValueError("invalid SSD memory row")
            return dict(zip(toks, wgts))

        tokens = np.frombuffer(tb, dtype="<i4")
        weights = np.frombuffer(wb, dtype="<f4")
        if (
            len(tokens) != len(weights)
            or not np.isfinite(weights).all()
            or (tokens.size and (int(tokens.min()) < 0 or int(tokens.max()) >= vocab_size))
        ):
            raise ValueError("invalid SSD memory row")
        return dict(zip(tokens.tolist(), weights.tolist()))

    def close(self):
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class OnlineMemory(SSDMemory):
    """Incremental uniform-reference L1 fit on SQLite, with exact count accumulation.

    Each update consumes complete independent documents. Changes become visible
    atomically on commit. Use one writer per database and separate read connections.
    """

    @classmethod
    def create(
        cls,
        directory,
        *,
        vocab_size,
        min_order=2,
        max_order=5,
        l1=0.05,
        min_count=1,
        cache_mib=8,
        tokenizer=None,
    ):
        if tokenizer is not None and len(tokenizer) != vocab_size:
            raise ValueError("tokenizer vocabulary size mismatch")
        cfg = _Config(
            vocab_size,
            min_order,
            max_order,
            float(l1),
            min_count,
            None if tokenizer is None else _vocab_hash(tokenizer),
        )
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        file = path / _FILE
        with file.open("xb"):
            pass
        db = sqlite3.connect(file)
        try:
            with db:
                db.execute(
                    "CREATE TABLE memory (key BLOB PRIMARY KEY, tokens BLOB NOT NULL, weights BLOB NOT NULL) WITHOUT ROWID"
                )
                db.execute("CREATE TABLE metadata (config TEXT, contexts INTEGER, nnz INTEGER)")
                db.execute("INSERT INTO metadata VALUES (?,0,0)", (json.dumps(asdict(cfg)),))
                db.execute(
                    "CREATE TABLE counts (key BLOB, token INTEGER, count INTEGER NOT NULL, PRIMARY KEY(key,token)) WITHOUT ROWID"
                )
        finally:
            db.close()
        return cls(directory, cache_mib=cache_mib)

    def __init__(self, directory, *, tokenizer=None, cache_mib=8):
        super().__init__(directory, tokenizer=tokenizer, cache_mib=cache_mib)
        self.close()
        self._db = sqlite3.connect(
            (Path(directory) / _FILE).resolve().as_uri() + "?mode=rw", uri=True
        )
        try:
            self._db.execute(f"PRAGMA cache_size={-1024 * cache_mib}")
            self._db.execute("PRAGMA trusted_schema=OFF")
            self._db.execute("SELECT count FROM counts LIMIT 1")
        except BaseException:
            self.close()
            raise

    def update(self, sequences):
        """Accumulate counts and refit only affected suffixes; no replay corpus required."""
        ctx_mat, offsets, tokens, counts = count_transitions_csr(
            sequences,
            self.config.vocab_size,
            self.config.min_order,
            self.config.max_order,
            min_count=1,
        )
        if len(ctx_mat) == 0:
            return self

        ctx_le = np.ascontiguousarray(ctx_mat, dtype="<i4")
        ctx_mv = memoryview(ctx_le).cast("B")
        row_bytes = self.config.max_order * 4
        pad_counts = (ctx_mat == -1).sum(axis=1).tolist()
        off_list = offsets.tolist()
        tok_list = tokens.tolist()
        cnt_list = counts.tolist()

        blobs: list[bytes] = []
        upsert_counts: list[tuple[bytes, int, int]] = []
        for r, pad in enumerate(pad_counts):
            b = bytes(ctx_mv[r * row_bytes + pad * 4 : (r + 1) * row_bytes])
            blobs.append(b)
            for idx_pos in range(off_list[r], off_list[r + 1]):
                upsert_counts.append((b, tok_list[idx_pos], cnt_list[idx_pos]))

        # Sort by key blob for sequential WITHOUT ROWID B-tree page locality
        upsert_counts.sort(key=itemgetter(0, 1))
        blobs.sort()

        min_count = self.config.min_count
        vocab_size = self.config.vocab_size
        l1 = self.config.l1

        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            contexts_n, nnz = self._db.execute("SELECT contexts, nnz FROM metadata").fetchone()
            self._db.executemany(
                "INSERT INTO counts VALUES (?,?,?) ON CONFLICT(key,token) DO UPDATE SET count=count+excluded.count",
                upsert_counts,
            )

            for start in range(0, len(blobs), 450):
                chunk_blobs = blobs[start : start + 450]
                ph = ",".join("?" * len(chunk_blobs))

                old_rows = self._db.execute(
                    f"SELECT length(tokens)/4 FROM memory WHERE key IN ({ph})", chunk_blobs
                ).fetchall()
                if old_rows:
                    contexts_n -= len(old_rows)
                    nnz -= sum(r[0] for r in old_rows)

                fetched = self._db.execute(
                    f"SELECT key, token, count FROM counts WHERE key IN ({ph}) ORDER BY key, token",
                    chunk_blobs,
                ).fetchall()

                # Group fetched (key, token, count) rows into CSR batch for vectorized fit_logits
                grp_blobs: list[bytes] = []
                grp_offsets = [0]
                flat_t: list[int] = []
                flat_c: list[int] = []
                prev_k: bytes | None = None
                cur_sum = 0
                cur_t: list[int] = []
                cur_c: list[int] = []
                to_delete: list[tuple[bytes]] = []
                seen_keys: set[bytes] = set()

                for kb, tok_id, cnt_val in fetched:
                    if kb != prev_k:
                        if prev_k is not None:
                            seen_keys.add(prev_k)
                            if cur_sum >= min_count:
                                grp_blobs.append(prev_k)
                                flat_t.extend(cur_t)
                                flat_c.extend(cur_c)
                                grp_offsets.append(len(flat_t))
                            else:
                                to_delete.append((prev_k,))
                        prev_k = kb
                        cur_sum = cnt_val
                        cur_t = [tok_id]
                        cur_c = [cnt_val]
                    else:
                        cur_sum += cnt_val
                        cur_t.append(tok_id)
                        cur_c.append(cnt_val)

                if prev_k is not None:
                    seen_keys.add(prev_k)
                    if cur_sum >= min_count:
                        grp_blobs.append(prev_k)
                        flat_t.extend(cur_t)
                        flat_c.extend(cur_c)
                        grp_offsets.append(len(flat_t))
                    else:
                        to_delete.append((prev_k,))

                for kb in chunk_blobs:
                    if kb not in seen_keys:
                        to_delete.append((kb,))

                to_upsert: list[tuple[bytes, bytes, bytes]] = []
                if grp_blobs:
                    arr_t = np.asarray(flat_t, dtype="<i4")
                    arr_c = np.asarray(flat_c, dtype=np.int64)
                    arr_off = np.asarray(grp_offsets, dtype=np.int64)
                    arr_w = fit_logits(arr_c, arr_off, vocab_size, l1)
                    keep = arr_w != 0
                    sizes = np.add.reduceat(keep.astype(np.int64), arr_off[:-1]).tolist()

                    kept_t = np.ascontiguousarray(arr_t[keep], dtype="<i4")
                    kept_w = np.ascontiguousarray(arr_w[keep], dtype="<f4")
                    mv_t = memoryview(kept_t).cast("B")
                    mv_w = memoryview(kept_w).cast("B")
                    cursor = 0
                    for kb, sz in zip(grp_blobs, sizes):
                        if sz > 0:
                            end_b = (cursor + sz) * 4
                            start_b = cursor * 4
                            to_upsert.append(
                                (kb, bytes(mv_t[start_b:end_b]), bytes(mv_w[start_b:end_b]))
                            )
                            contexts_n += 1
                            nnz += sz
                            cursor += sz
                        else:
                            to_delete.append((kb,))

                if to_delete:
                    self._db.executemany("DELETE FROM memory WHERE key=?", to_delete)
                if to_upsert:
                    self._db.executemany(
                        "INSERT OR REPLACE INTO memory VALUES (?,?,?)", to_upsert
                    )

            self._db.execute("UPDATE metadata SET contexts=?,nnz=?", (contexts_n, nnz))
        self.num_contexts, self.nnz = contexts_n, nnz
        return self

    def update_texts(self, texts, tokenizer):
        if isinstance(texts, str):
            raise TypeError("pass a collection of documents")
        self._check_tokenizer(tokenizer)
        from itertools import islice

        def documents():
            it = iter(texts)
            while batch := list(islice(it, 1024)):
                yield from tokenizer(batch, add_special_tokens=False)["input_ids"]

        return self.update(documents())
