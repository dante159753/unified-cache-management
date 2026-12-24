# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import array
import ast
import hashlib
import inspect
import pickle
import struct
import sys
import textwrap
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

try:
    from ucm.shared.hasher import ucmhasher as _ucmhasher
except ImportError:  # pragma: no cover - optional compiled fast path
    _ucmhasher = None

_SUPPORTED_BLOCK_HASH_ALGOS = ("mmh3", "md5")


def _mmh3_x64_128(data: bytes, seed1: int = 0, seed2: int = 0) -> tuple[int, int]:
    """Pure-Python MurmurHash3_x64_128 matching ucmhasher bit-for-bit."""
    mask = 0xFFFFFFFFFFFFFFFF
    c1 = 0x87C37B91114253D5
    c2 = 0x4CF5AD432745937F
    h1 = seed1 & mask
    h2 = seed2 & mask
    length = len(data)
    nblocks = length // 16
    mv = memoryview(data)

    for i in range(nblocks):
        k1, k2 = struct.unpack_from("<2Q", mv, i * 16)
        k1 = (k1 * c1) & mask
        k1 = ((k1 << 31) | (k1 >> 33)) & mask
        k1 = (k1 * c2) & mask
        h1 ^= k1
        h1 = ((h1 << 27) | (h1 >> 37)) & mask
        h1 = (h1 + h2) & mask
        h1 = (h1 * 5 + 0x52DCE729) & mask

        k2 = (k2 * c2) & mask
        k2 = ((k2 << 33) | (k2 >> 31)) & mask
        k2 = (k2 * c1) & mask
        h2 ^= k2
        h2 = ((h2 << 31) | (h2 >> 33)) & mask
        h2 = (h2 + h1) & mask
        h2 = (h2 * 5 + 0x38495AB5) & mask

    tail = mv[nblocks * 16 :]
    rem = length & 15
    k1 = 0
    k2 = 0
    if rem > 8:
        for j in range(rem - 1, 7, -1):
            k2 = (k2 << 8) | tail[j]
        k2 = (k2 * c2) & mask
        k2 = ((k2 << 33) | (k2 >> 31)) & mask
        k2 = (k2 * c1) & mask
        h2 ^= k2
    if rem > 0:
        for j in range(min(rem, 8) - 1, -1, -1):
            k1 = (k1 << 8) | tail[j]
        k1 = (k1 * c1) & mask
        k1 = ((k1 << 31) | (k1 >> 33)) & mask
        k1 = (k1 * c2) & mask
        h1 ^= k1

    h1 ^= length
    h2 ^= length
    h1 = (h1 + h2) & mask
    h2 = (h2 + h1) & mask
    for shift, mult in (
        (33, 0xFF51AFD7ED558CCD),
        (33, 0xC4CEB9FE1A85EC53),
        (33, 1),
    ):
        h1 ^= h1 >> shift
        h1 = (h1 * mult) & mask
        h2 ^= h2 >> shift
        h2 = (h2 * mult) & mask
    h1 = (h1 + h2) & mask
    h2 = (h2 + h1) & mask
    return h1, h2


if TYPE_CHECKING:
    from vllm.v1.request import Request

try:
    from vllm.v1.core.kv_cache_utils import generate_block_hash_extra_keys
except ImportError:  # pragma: no cover - depends on the installed vLLM version
    generate_block_hash_extra_keys = None

try:
    from vllm.v1.core.kv_cache_utils import (
        generate_lookahead_block_hash_extra_keys,
    )
except ImportError:  # pragma: no cover - vLLM < 0.34 has no lookahead hashing
    generate_lookahead_block_hash_extra_keys = None


class RequestHashError(RuntimeError):
    """Raised when UCM cannot safely hash all KV-affecting request semantics."""


def _request_has_extra_hash_semantics(request: "Request") -> bool:
    return bool(
        getattr(request, "mm_features", None)
        or getattr(request, "lora_request", None) is not None
        or getattr(request, "cache_salt", None)
        or getattr(request, "prompt_embeds", None) is not None
    )


def _validate_request_hash_semantics(
    request: "Request", num_hash_lookahead_tokens: int = 0
) -> None:
    if not _request_has_extra_hash_semantics(request):
        return
    helper = (
        generate_lookahead_block_hash_extra_keys
        if num_hash_lookahead_tokens
        else generate_block_hash_extra_keys
    )
    if helper is None:
        name = (
            "generate_lookahead_block_hash_extra_keys"
            if num_hash_lookahead_tokens
            else "generate_block_hash_extra_keys"
        )
        raise RequestHashError(
            f"The installed vLLM does not expose {name}(), "
            "but this request contains KV-affecting semantics beyond token IDs."
        )


def _generate_extra_keys_with_lookahead(
    request: "Request",
    start_token_idx: int,
    end_token_idx: int,
    start_mm_idx: int,
    num_hash_lookahead_tokens: int,
) -> tuple[tuple[Any, ...] | None, int]:
    """Include the drafter's lookahead tokens in both full and partial keys."""
    try:
        if not num_hash_lookahead_tokens:
            if generate_block_hash_extra_keys is None:
                return None, start_mm_idx
            return generate_block_hash_extra_keys(
                request, start_token_idx, end_token_idx, start_mm_idx
            )

        hash_end = end_token_idx + num_hash_lookahead_tokens
        extra_keys, mm_idx = None, start_mm_idx
        if generate_lookahead_block_hash_extra_keys is not None:
            extra_keys, mm_idx = generate_lookahead_block_hash_extra_keys(
                request, start_token_idx, end_token_idx, hash_end, start_mm_idx
            )
        return (extra_keys, *request.all_token_ids[end_token_idx:hash_end]), mm_idx
    except Exception as exc:
        raise RequestHashError(
            "Failed to generate vLLM block hash extra keys for UCM: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _collect_layout_classes() -> list[type]:
    """KVCacheLayout subclasses (recursive) plus the standalone HMA layout.
    The explicit imports pin the class set so scheduler and worker compute
    an identical digest.
    """
    import ucm.integration.vllm.hla_connector
    import ucm.integration.vllm.hma_connector as hma_module
    import ucm.integration.vllm.ucm_connector as ucm_module

    classes: set[type] = set()

    def walk(cls: type) -> None:
        classes.add(cls)
        for subclass in cls.__subclasses__():
            walk(subclass)

    walk(ucm_module.KVCacheLayout)
    classes.add(hma_module.KVCacheGroupLayout)
    return sorted(classes, key=lambda cls: f"{cls.__module__}.{cls.__qualname__}")


def _layout_source_digest() -> str:
    """Digest of the normalized source of all layout classes; any
    behavior-relevant layout change re-keys every block hash. Falls back
    to the installed package version when sources are unavailable."""
    try:
        digest = hashlib.sha256()
        for cls in _collect_layout_classes():
            source = inspect.getsource(cls)
            tree = ast.parse(textwrap.dedent(source))
            digest.update(f"{cls.__module__}.{cls.__qualname__}:".encode("utf-8"))
            digest.update(ast.dump(tree, include_attributes=False).encode("utf-8"))
        return digest.hexdigest()[:16]
    except OSError:
        # Sourceless deployment: fall back to per-version isolation.
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("uc-manager")
        except PackageNotFoundError:
            return "unknown"


class RequestHasher:
    """Generate stable identifiers using caller-provided namespace metadata."""

    # Process-wide: `vllm_config.num_hash_lookahead_tokens` is fixed once the
    # engine is configured and every connector builds its hashers from that one
    # config, so a class default keeps the construction sites unchanged.
    num_hash_lookahead_tokens: int = 0
    block_hash_algo: str = "mmh3"

    @classmethod
    def configure(
        cls,
        num_hash_lookahead_tokens: int,
        *,
        block_hash_algo: str | None = None,
    ) -> None:
        """Bind engine-level hashing settings for hashers built afterwards."""
        cls.num_hash_lookahead_tokens = max(int(num_hash_lookahead_tokens), 0)
        if block_hash_algo is not None:
            algo = str(block_hash_algo).strip().lower()
            supported = globals().get("_SUPPORTED_BLOCK_HASH_ALGOS", ("mmh3", "md5"))
            if algo not in supported:
                raise ValueError(
                    f"Unsupported block_hash_algo={block_hash_algo!r}; "
                    f"expected one of {supported}."
                )
            cls.block_hash_algo = algo

    def __init__(self, meta: str):
        self.meta_bytes = meta.encode("utf-8")
        self.seed = self("UCM_HASH_SEED")

    def __call__(self, input_data) -> bytes:
        if isinstance(input_data, bytes):
            input_bytes = input_data
        else:
            input_bytes = pickle.dumps(input_data, protocol=pickle.HIGHEST_PROTOCOL)

        h = hashlib.md5(self.meta_bytes + input_bytes)
        return h.digest()

    def compute_partial_block_hash_chain(
        self,
        request: "Request",
        parent_hash: bytes,
        block_start: int,
        end_token: int,
        match_unit: int,
    ) -> dict[int, bytes]:
        """Rebuild a target block's hash chain at match_unit granularity."""
        if match_unit <= 0 or block_start % match_unit != 0:
            raise ValueError(
                f"block_start={block_start} must align to match_unit={match_unit}."
            )
        if end_token < block_start or end_token % match_unit != 0:
            raise ValueError(
                f"end_token={end_token} must be aligned to match_unit={match_unit} "
                f"and no earlier than block_start={block_start}."
            )
        token_ids = request.all_token_ids
        lookahead = self.num_hash_lookahead_tokens
        if end_token > len(token_ids) - lookahead:
            raise ValueError(
                f"end_token={end_token} exceeds request length={len(token_ids)} "
                f"minus num_hash_lookahead_tokens={lookahead}."
            )
        _validate_request_hash_semantics(request, lookahead)

        parent = parent_hash
        curr_mm_idx = 0
        block_hashes: dict[int, bytes] = {}
        for start in range(block_start, end_token, match_unit):
            end = start + match_unit
            extra_keys, curr_mm_idx = _generate_extra_keys_with_lookahead(
                request, start, end, curr_mm_idx, lookahead
            )
            parent = self(
                (
                    b"UCM_PARTIAL_BLOCK_V1",
                    parent,
                    tuple(token_ids[start:end]),
                    extra_keys,
                )
            )
            block_hashes[end] = parent
        return block_hashes

    def make_request_block_hasher(
        self,
        block_size: int,
        initial_hash: bytes | None = None,
        num_hash_lookahead_tokens: int | None = None,
        cache_size: int = 0,
        algo: str | None = None,
    ) -> Callable[["Request"], list[bytes]]:
        """Bind a reusable request hasher to one block size and chain root.

        When ``cache_size > 0``, caches ``(parent_hash, block_tokens[, extra_keys])``
        transitions in a bounded LRU map so repeated multi-turn prompts and
        shared prefixes skip redundant pickling and MD5 hashing on the slow path.
        """
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}.")
        if cache_size < 0:
            raise ValueError(f"cache_size must be non-negative, got {cache_size}.")

        resolved_algo = (
            self.block_hash_algo if algo is None else str(algo).strip().lower()
        )
        supported = globals().get("_SUPPORTED_BLOCK_HASH_ALGOS", ("mmh3", "md5"))
        if resolved_algo not in supported:
            raise ValueError(
                f"Unsupported block_hash_algo={resolved_algo!r}; "
                f"expected one of {supported}."
            )

        root = self.seed if initial_hash is None else initial_hash
        use_mmh3 = resolved_algo == "mmh3"
        binary_meta = self.meta_bytes + (
            b"UCM_BLOCK_U32_MMH3_V1" if use_mmh3 else b"UCM_BLOCK_U32_V1"
        )
        binary_base_md5 = None if use_mmh3 else hashlib.md5(binary_meta)
        mmh3_fn = globals().get("_mmh3_x64_128")
        mmh3_seeds = (
            mmh3_fn(binary_meta, 0, 0) if (use_mmh3 and mmh3_fn is not None) else None
        )
        hot_cache: dict[tuple[Any, ...], bytes] | None = {} if cache_size > 0 else None
        cold_cache: dict[tuple[Any, ...], bytes] = {}
        gen_cap = max(1, (cache_size + 1) // 2) if cache_size > 0 else 0

        def hash_request(
            request: "Request",
            prev_block_hashes: list[bytes] | None = None,
        ) -> list[bytes]:
            """Hash the full blocks of a request.

            With ``prev_block_hashes``, continue that chain and return only
            the hashes of the full blocks after it.
            """
            nonlocal hot_cache, cold_cache
            lookahead = (
                self.num_hash_lookahead_tokens
                if num_hash_lookahead_tokens is None
                else num_hash_lookahead_tokens
            )
            _validate_request_hash_semantics(request, lookahead)
            token_ids = request.all_token_ids
            has_extra = bool(
                getattr(request, "mm_features", None)
                or getattr(request, "lora_request", None) is not None
                or getattr(request, "cache_salt", None)
                or getattr(request, "prompt_embeds", None) is not None
            )
            # A block's hash needs the tokens its drafter KV reads ahead, so the
            # last `lookahead` tokens cannot complete one.
            num_tokens = len(token_ids) - lookahead
            parent = root
            first_start = 0
            if prev_block_hashes:
                parent = prev_block_hashes[-1]
                first_start = len(prev_block_hashes) * block_size

            if not has_extra and not lookahead:
                full_end = (
                    first_start
                    + ((num_tokens - first_start) // block_size) * block_size
                )
                if full_end <= first_start:
                    return []
                # Prefer the backing Python list to hit O(1) PyList indexing in C++.
                # For any other custom sequence wrapper, slice only [first_start:full_end]
                # so 1-block incremental decode hashes never iterate the entire prompt.
                raw_tokens = getattr(request, "_all_token_ids", None)
                if not isinstance(raw_tokens, (list, tuple)) or len(raw_tokens) != len(
                    token_ids
                ):
                    raw_tokens = getattr(token_ids, "_x", token_ids)
                cpp_start = first_start
                cpp_end = full_end
                if not isinstance(raw_tokens, (list, tuple)):
                    raw_tokens = raw_tokens[first_start:full_end]
                    cpp_start = 0
                    cpp_end = full_end - first_start
                cpp_hasher = globals().get("_ucmhasher")
                if cpp_hasher is not None:
                    cpp_result = cpp_hasher.hash_block_tokens_u32(
                        binary_meta,
                        parent,
                        raw_tokens,
                        cpp_start,
                        cpp_end,
                        block_size,
                        resolved_algo,
                    )
                    if cpp_result is not None:
                        return cpp_result
                array_mod = globals().get("array")
                if array_mod is not None:
                    try:
                        tok_array = array_mod.array("I", raw_tokens[cpp_start:cpp_end])
                    except (OverflowError, TypeError):
                        tok_array = None
                    if tok_array is not None and tok_array.itemsize == 4:
                        sys_mod = globals().get("sys")
                        if sys_mod is not None and sys_mod.byteorder != "little":
                            tok_array.byteswap()
                        raw = memoryview(tok_array).cast("B")
                        step = block_size * 4
                        fast_hashes: list[bytes] = []
                        cur_parent = parent
                        if use_mmh3 and mmh3_seeds is not None and mmh3_fn is not None:
                            struct_mod = globals().get("struct")
                            s1, s2 = mmh3_seeds
                            for off in range(0, len(raw), step):
                                h1, h2 = mmh3_fn(
                                    cur_parent + bytes(raw[off : off + step]),
                                    s1,
                                    s2,
                                )
                                cur_parent = struct_mod.pack("<2Q", h1, h2)
                                fast_hashes.append(cur_parent)
                            return fast_hashes
                        if binary_base_md5 is not None:
                            for off in range(0, len(raw), step):
                                h = binary_base_md5.copy()
                                h.update(cur_parent)
                                h.update(raw[off : off + step])
                                cur_parent = h.digest()
                                fast_hashes.append(cur_parent)
                            return fast_hashes

            curr_mm_idx = 0
            block_hashes: list[bytes] = []

            for start in range(first_start, len(token_ids), block_size):
                end = start + block_size
                if end > num_tokens:
                    break

                if has_extra or lookahead:
                    extra_keys, curr_mm_idx = _generate_extra_keys_with_lookahead(
                        request,
                        start,
                        end,
                        curr_mm_idx,
                        lookahead,
                    )
                else:
                    extra_keys = None
                block_tokens = tuple(token_ids[start:end])
                if hot_cache is not None:
                    cache_key: tuple[Any, ...] | None = (
                        (parent, block_tokens)
                        if extra_keys is None
                        else (parent, block_tokens, extra_keys)
                    )
                    try:
                        cached = hot_cache.get(cache_key)
                        if cached is not None:
                            parent = cached
                            block_hashes.append(parent)
                            continue
                        cached = cold_cache.get(cache_key)
                    except TypeError:
                        cached = None
                        cache_key = None
                    if cached is None:
                        cached = self((parent, block_tokens, extra_keys))
                    if cache_key is not None:
                        if len(hot_cache) >= gen_cap:
                            cold_cache = hot_cache
                            hot_cache = {}
                        hot_cache[cache_key] = cached
                    parent = cached
                else:
                    parent = self((parent, block_tokens, extra_keys))
                block_hashes.append(parent)

            return block_hashes

        return hash_request


def build_prompt_hash_transfer_params(
    request: Any,
    block_hashes: Sequence[bytes],
    block_size: int,
    request_hasher: RequestHasher | None,
) -> dict[str, object] | None:
    """Export the last prompt block hash for PD remote decode handoff."""
    kv_params = getattr(request, "kv_transfer_params", None)
    if not isinstance(kv_params, dict) or not kv_params.get("do_remote_decode"):
        return None
    if block_size <= 0:
        return None
    if getattr(request_hasher, "num_hash_lookahead_tokens", 0) != 0:
        return None
    prompt_tokens = getattr(request, "num_prompt_tokens", None)
    if prompt_tokens is None:
        prompt_tokens = getattr(request, "num_tokens", 0)
    prompt_full_blocks = prompt_tokens // block_size
    if prompt_full_blocks <= 0 or len(block_hashes) < prompt_full_blocks:
        return None
    last_hash = block_hashes[prompt_full_blocks - 1]
    if not isinstance(last_hash, (bytes, bytearray)) or not last_hash:
        return None
    return {
        "ucm_prompt_last_hash": bytes(last_hash).hex(),
        "ucm_prompt_num_blocks": prompt_full_blocks,
        "ucm_hash_block_size": block_size,
        "ucm_hash_algo": getattr(request_hasher, "block_hash_algo", "mmh3"),
    }


def restore_prompt_hashes_from_transfer_params(
    request: Any,
    block_size: int,
    request_hasher: RequestHasher | None,
) -> list[bytes] | None:
    """Reconstruct a prompt-prefix hash list from P-side kv_transfer_params.

    Only the tail hash is needed to continue the decode block hash chain on D;
    earlier prompt slots are never dumped on D and stay empty placeholders.
    """
    if block_size <= 0:
        return None
    if getattr(request_hasher, "num_hash_lookahead_tokens", 0) != 0:
        return None
    kv_params = getattr(request, "kv_transfer_params", None)
    if not isinstance(kv_params, dict):
        return None
    if kv_params.get("ucm_hash_block_size") != block_size:
        return None
    if kv_params.get("ucm_hash_algo") != getattr(
        request_hasher, "block_hash_algo", "mmh3"
    ):
        return None
    prompt_tokens = getattr(request, "num_prompt_tokens", None)
    if prompt_tokens is None:
        prompt_tokens = getattr(request, "num_tokens", 0)
    prompt_full_blocks = prompt_tokens // block_size
    if (
        prompt_full_blocks <= 0
        or kv_params.get("ucm_prompt_num_blocks") != prompt_full_blocks
    ):
        return None
    raw_hex = kv_params.get("ucm_prompt_last_hash")
    if not isinstance(raw_hex, str) or not raw_hex:
        return None
    try:
        last_hash = bytes.fromhex(raw_hex)
    except ValueError:
        return None
    if not last_hash:
        return None
    return [b""] * (prompt_full_blocks - 1) + [last_hash]


__all__ = [
    "RequestHashError",
    "RequestHasher",
    "build_prompt_hash_transfer_params",
    "restore_prompt_hashes_from_transfer_params",
]
