# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Unit tests for the binary fast path and C++ hook in RequestHasher."""

import hashlib
import struct
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
HASHER_PATH = ROOT / "ucm/integration/vllm/request_hasher.py"


def _load_hasher_module():
    namespace = {"__name__": "request_hasher"}
    source = HASHER_PATH.read_text(encoding="utf-8-sig")
    exec(compile(source, str(HASHER_PATH), "exec"), namespace)
    return namespace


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


def test_binary_fast_path_matches_reference_and_incremental_continuation():
    mod = _load_hasher_module()
    mod["_ucmhasher"] = None
    hasher = mod["RequestHasher"]("meta:v1")
    block_hasher = hasher.make_request_block_hasher(4, b"init-7b")

    tokens = list(range(10, 29))  # 4 full blocks + 3 trailing tokens
    full = block_hasher(_make_request(tokens))
    assert len(full) == 4

    # Verify exact wire format: MD5(meta || b"UCM_BLOCK_U32_V1" || parent || le_u32[4]).
    parent = b"init-7b"
    expected = []
    for start in range(0, 16, 4):
        h = hashlib.md5(b"meta:v1" + b"UCM_BLOCK_U32_V1")
        h.update(parent)
        h.update(struct.pack("<4I", *tokens[start : start + 4]))
        parent = h.digest()
        expected.append(parent)
    assert full == expected

    # Incremental continuation must match full hashing block-for-block.
    prefix = block_hasher(_make_request(tokens[:10]))  # 2 full blocks
    assert prefix == full[:2]
    tail = block_hasher(_make_request(tokens), prev_block_hashes=prefix)
    assert tail == full[2:]
    assert block_hasher(_make_request(tokens[:18]), prev_block_hashes=full) == []


def test_cpp_hook_invoked_and_falls_back_on_none():
    mod = _load_hasher_module()
    calls = []

    def fake_cpp(meta_bytes, parent_hash, token_ids, start, end, block_size):
        calls.append((meta_bytes, parent_hash, start, end, block_size))
        if any(t < 0 or t > 0xFFFFFFFF for t in token_ids[start:end]):
            return None
        return [b"\xab" * 16 for _ in range((end - start) // block_size)]

    mod["_ucmhasher"] = SimpleNamespace(hash_block_tokens_u32=fake_cpp)
    hasher = mod["RequestHasher"]("meta:cpp")
    block_hasher = hasher.make_request_block_hasher(4)

    res = block_hasher(_make_request(list(range(9))))
    assert res == [b"\xab" * 16, b"\xab" * 16]
    assert calls == [(b"meta:cppUCM_BLOCK_U32_V1", hasher.seed, 0, 8, 4)]

    # Negative token causes C++ hook to return None and Python to fall back safely.
    neg_res = block_hasher(_make_request([-1, 2, 3, 4]))
    assert len(neg_res) == 1
    assert neg_res[0] != b"\xab" * 16

    # Lookahead must bypass the binary fast path.
    calls.clear()
    la_hasher = hasher.make_request_block_hasher(4, num_hash_lookahead_tokens=1)
    la_res = la_hasher(_make_request(list(range(9))))
    assert len(la_res) == 2
    assert calls == []
