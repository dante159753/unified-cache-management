# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Unit tests for the binary fast path, algo config, and C++ hook in RequestHasher."""

import hashlib
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
HASHER_PATH = ROOT / "ucm/integration/vllm/request_hasher.py"


def _load_hasher_module():
    namespace = {"__name__": "request_hasher"}
    source = HASHER_PATH.read_text(encoding="utf-8-sig")
    exec(compile(source, str(HASHER_PATH), "exec"), namespace)
    return namespace


class _FakeConstantList:
    """Minimal stand-in for vLLM's ConstantList (wraps a Python list in _x)."""

    def __init__(self, items):
        self._x = list(items)

    def __len__(self):
        return len(self._x)

    def __getitem__(self, idx):
        return self._x[idx]


def _make_request(token_ids, **extra):
    defaults = dict(
        all_token_ids=token_ids,
        mm_features=[],
        lora_request=None,
        cache_salt=None,
        prompt_embeds=None,
    )
    defaults.update(extra)
    return SimpleNamespace(**defaults)


def test_md5_binary_fast_path_matches_reference_and_incremental():
    mod = _load_hasher_module()
    mod["_ucmhasher"] = None
    hasher = mod["RequestHasher"]("meta:v1")
    block_hasher = hasher.make_request_block_hasher(4, b"init-7b", algo="md5")

    tokens = list(range(10, 29))  # 4 full blocks + 3 trailing tokens
    full = block_hasher(_make_request(tokens))
    assert len(full) == 4

    parent = b"init-7b"
    expected = []
    for start in range(0, 16, 4):
        h = hashlib.md5(b"meta:v1" + b"UCM_BLOCK_U32_V1")
        h.update(parent)
        h.update(struct.pack("<4I", *tokens[start : start + 4]))
        parent = h.digest()
        expected.append(parent)
    assert full == expected

    prefix = block_hasher(_make_request(tokens[:10]))
    assert prefix == full[:2]
    tail = block_hasher(_make_request(tokens), prev_block_hashes=prefix)
    assert tail == full[2:]
    assert block_hasher(_make_request(tokens[:18]), prev_block_hashes=full) == []


def test_mmh3_default_fast_path_incremental_and_domain_isolation():
    mod = _load_hasher_module()
    mod["_ucmhasher"] = None
    hasher = mod["RequestHasher"]("meta:v1")
    mmh3_hasher = hasher.make_request_block_hasher(4, b"init-7b")
    md5_hasher = hasher.make_request_block_hasher(4, b"init-7b", algo="md5")

    tokens = list(range(10, 29))
    mmh3_full = mmh3_hasher(_make_request(_FakeConstantList(tokens)))
    md5_full = md5_hasher(_make_request(tokens))
    assert len(mmh3_full) == 4
    assert all(len(h) == 16 for h in mmh3_full)
    assert mmh3_full != md5_full

    # Incremental continuation with mmh3 must match full hashing block-for-block.
    prefix = mmh3_hasher(_make_request(tokens[:10]))
    assert prefix == mmh3_full[:2]
    assert mmh3_hasher(_make_request(tokens), prev_block_hashes=prefix) == mmh3_full[2:]


def test_configure_block_hash_algo_and_validation():
    mod = _load_hasher_module()
    mod["_ucmhasher"] = None
    cls = mod["RequestHasher"]
    cls.configure(0, block_hash_algo="md5")
    assert cls.block_hash_algo == "md5"
    h = cls("meta:cfg")
    assert h.make_request_block_hasher(4)(_make_request(list(range(8)))) == (
        h.make_request_block_hasher(4, algo="md5")(_make_request(list(range(8))))
    )
    cls.configure(0, block_hash_algo="mmh3")
    assert cls.block_hash_algo == "mmh3"
    with pytest.raises(ValueError, match="Unsupported block_hash_algo"):
        cls.configure(0, block_hash_algo="unknown")


def test_cpp_hook_unwraps_constant_list_forwards_algo_and_falls_back():
    mod = _load_hasher_module()
    calls = []

    def fake_cpp(meta_bytes, parent_hash, token_ids, start, end, block_size, algo):
        calls.append(
            (meta_bytes, parent_hash, type(token_ids), start, end, block_size, algo)
        )
        if any(t < 0 or t > 0xFFFFFFFF for t in token_ids[start:end]):
            return None
        return [b"\xab" * 16 for _ in range((end - start) // block_size)]

    mod["_ucmhasher"] = SimpleNamespace(hash_block_tokens_u32=fake_cpp)
    hasher = mod["RequestHasher"]("meta:cpp")
    mmh3_hasher = hasher.make_request_block_hasher(4)

    res = mmh3_hasher(_make_request(_FakeConstantList(range(9))))
    assert res == [b"\xab" * 16, b"\xab" * 16]
    assert calls == [
        (b"meta:cppUCM_BLOCK_U32_MMH3_V1", hasher.seed, list, 0, 8, 4, "mmh3")
    ]

    # Explicit md5 selection forwards algo="md5" with the MD5 tag.
    calls.clear()
    md5_hasher = hasher.make_request_block_hasher(4, algo="md5")
    md5_hasher(_make_request(list(range(9))))
    assert calls == [(b"meta:cppUCM_BLOCK_U32_V1", hasher.seed, list, 0, 8, 4, "md5")]

    # Negative token causes C++ hook to return None and Python to fall back safely.
    neg_res = mmh3_hasher(_make_request([-1, 2, 3, 4]))
    assert len(neg_res) == 1
    assert neg_res[0] != b"\xab" * 16

    # Lookahead must bypass the binary fast path.
    calls.clear()
    la_hasher = hasher.make_request_block_hasher(4, num_hash_lookahead_tokens=1)
    la_res = la_hasher(_make_request(list(range(9))))
    assert len(la_res) == 2
    assert calls == []


def test_opaque_sequence_slices_only_incremental_window():
    """Custom sequence wrappers without _x must slice [first_start:full_end] only."""

    class _OpaqueSeq:
        def __init__(self, items):
            self._items = list(items)
            self.slices = []

        def __len__(self):
            return len(self._items)

        def __iter__(self):
            raise AssertionError("Must not iterate the entire token sequence")

        def __getitem__(self, idx):
            assert isinstance(idx, slice)
            self.slices.append((idx.start, idx.stop))
            return self._items[idx]

    mod = _load_hasher_module()
    calls = []

    def fake_cpp(meta_bytes, parent_hash, token_ids, start, end, block_size, algo):
        calls.append((type(token_ids), len(token_ids), start, end, block_size, algo))
        return [b"\xcd" * 16 for _ in range((end - start) // block_size)]

    mod["_ucmhasher"] = SimpleNamespace(hash_block_tokens_u32=fake_cpp)
    hasher = mod["RequestHasher"]("meta:opaque")
    block_hasher = hasher.make_request_block_hasher(4)

    seq = _OpaqueSeq(range(20))
    prev = [b"\x01" * 16] * 4  # 16 tokens already hashed
    res = block_hasher(_make_request(seq), prev_block_hashes=prev)
    assert res == [b"\xcd" * 16]
    assert seq.slices == [(16, 20)]
    assert calls == [(list, 4, 0, 4, 4, "mmh3")]

    # When request exposes backing _all_token_ids, pass it directly without slicing.
    calls.clear()
    backing = list(range(20))
    req = _make_request(_OpaqueSeq(backing), _all_token_ids=backing)
    res2 = block_hasher(req, prev_block_hashes=prev)
    assert res2 == [b"\xcd" * 16]
    assert req.all_token_ids.slices == []
    assert calls == [(list, 20, 16, 20, 4, "mmh3")]


def test_pd_prompt_hash_handoff_continues_exact_decode_chain():
    mod = _load_hasher_module()
    cls = mod["RequestHasher"]
    cls.configure(0, block_hash_algo="mmh3")
    hasher = cls("meta:pd-handoff")
    block_hasher = hasher.make_request_block_hasher(4)
    build_params = mod["build_prompt_hash_transfer_params"]
    restore_hashes = mod["restore_prompt_hashes_from_transfer_params"]

    prompt_tokens = list(range(100, 114))  # 14 tokens -> 3 full blocks (12 tokens)
    decode_tokens = list(range(200, 210))  # +10 decode tokens -> 24 total -> 6 blocks
    full_tokens = prompt_tokens + decode_tokens

    p_req = _make_request(
        prompt_tokens,
        num_prompt_tokens=len(prompt_tokens),
        num_tokens=len(prompt_tokens),
        kv_transfer_params={"do_remote_decode": True},
    )
    p_hashes = block_hasher(p_req)
    assert len(p_hashes) == 3

    txfer = build_params(p_req, p_hashes, 4, hasher)
    assert txfer == {
        "ucm_prompt_last_hash": p_hashes[2].hex(),
        "ucm_prompt_num_blocks": 3,
        "ucm_hash_block_size": 4,
        "ucm_hash_algo": "mmh3",
    }

    # D side receives the prompt + kv_transfer_params, restores prefix without
    # rehashing prompt blocks, and continues hashing decode blocks bit-for-bit.
    d_req = _make_request(
        full_tokens,
        num_prompt_tokens=len(prompt_tokens),
        num_tokens=len(full_tokens),
        kv_transfer_params=dict(txfer),
    )
    restored = restore_hashes(d_req, 4, hasher)
    assert restored == [b"", b"", p_hashes[2]]
    restored.extend(block_hasher(d_req, restored))

    expected_full = block_hasher(_make_request(full_tokens))
    assert len(restored) == len(expected_full) == 6
    assert restored[2:] == expected_full[2:]


def test_pd_prompt_hash_handoff_guards():
    mod = _load_hasher_module()
    cls = mod["RequestHasher"]
    cls.configure(0, block_hash_algo="mmh3")
    hasher = cls("meta:pd-guards")
    build_params = mod["build_prompt_hash_transfer_params"]
    restore_hashes = mod["restore_prompt_hashes_from_transfer_params"]

    hashes = [b"\xaa" * 16, b"\xbb" * 16]
    # Non-remote-decode request must not emit transfer params.
    local_req = _make_request(
        list(range(8)), num_prompt_tokens=8, num_tokens=8, kv_transfer_params=None
    )
    assert build_params(local_req, hashes, 4, hasher) is None

    # Algo / block_size / num_blocks mismatch must return None for safe fallback.
    good_txfer = {
        "ucm_prompt_last_hash": hashes[1].hex(),
        "ucm_prompt_num_blocks": 2,
        "ucm_hash_block_size": 4,
        "ucm_hash_algo": "mmh3",
    }
    d_req = _make_request(
        list(range(8)),
        num_prompt_tokens=8,
        num_tokens=8,
        kv_transfer_params=good_txfer,
    )
    assert restore_hashes(d_req, 4, hasher) == [b"", hashes[1]]
    assert restore_hashes(d_req, 8, hasher) is None
    cls.configure(0, block_hash_algo="md5")
    md5_hasher = cls("meta:pd-guards")
    assert restore_hashes(d_req, 4, md5_hasher) is None
    cls.configure(1, block_hash_algo="mmh3")
    lookahead_hasher = cls("meta:pd-guards")
    assert restore_hashes(d_req, 4, lookahead_hasher) is None
