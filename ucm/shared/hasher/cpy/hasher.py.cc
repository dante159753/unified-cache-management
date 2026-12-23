/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace UC::Hasher {

namespace {

inline uint32_t Rotl32(uint32_t x, uint32_t n) noexcept
{
    return (x << n) | (x >> (32U - n));
}

inline uint64_t Rotl64(uint64_t x, uint32_t n) noexcept
{
    return (x << n) | (x >> (64U - n));
}

inline uint32_t LoadLe32(const uint8_t* p) noexcept
{
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8U) |
           (static_cast<uint32_t>(p[2]) << 16U) | (static_cast<uint32_t>(p[3]) << 24U);
}

inline uint64_t LoadLe64(const uint8_t* p) noexcept
{
    return static_cast<uint64_t>(LoadLe32(p)) | (static_cast<uint64_t>(LoadLe32(p + 4)) << 32U);
}

inline void StoreLe32(uint8_t* p, uint32_t v) noexcept
{
    p[0] = static_cast<uint8_t>(v & 0xFFU);
    p[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
    p[2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
    p[3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
}

inline void StoreLe64(uint8_t* p, uint64_t v) noexcept
{
    StoreLe32(p, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    StoreLe32(p + 4, static_cast<uint32_t>(v >> 32U));
}

// Self-contained RFC 1321 MD5 (unrolled 64 rounds) for zero-dependency parity with hashlib.md5.
struct Md5State {
    uint32_t h[4]{0x67452301U, 0xEFCDAB89U, 0x98BADCFEU, 0x10325476U};
    uint64_t totalBytes{0};
    uint8_t buffer[64]{};
    size_t bufferLen{0};

    static void Transform(uint32_t state[4], const uint8_t block[64]) noexcept
    {
        uint32_t m[16];
        for (size_t i = 0; i < 16; ++i) { m[i] = LoadLe32(block + i * 4); }

        uint32_t a = state[0];
        uint32_t b = state[1];
        uint32_t c = state[2];
        uint32_t d = state[3];

#define UCM_MD5_STEP(f, w, x, y, z, data, s, t) \
    do {                                        \
        (w) += (f) + (data) + (t);              \
        (w) = (x) + Rotl32((w), (s));           \
    } while (0)

        // Round 1
        UCM_MD5_STEP((b & c) | ((~b) & d), a, b, c, d, m[0], 7, 0xD76AA478U);
        UCM_MD5_STEP((a & b) | ((~a) & c), d, a, b, c, m[1], 12, 0xE8C7B756U);
        UCM_MD5_STEP((d & a) | ((~d) & b), c, d, a, b, m[2], 17, 0x242070DBU);
        UCM_MD5_STEP((c & d) | ((~c) & a), b, c, d, a, m[3], 22, 0xC1BDCEEEU);
        UCM_MD5_STEP((b & c) | ((~b) & d), a, b, c, d, m[4], 7, 0xF57C0FAFU);
        UCM_MD5_STEP((a & b) | ((~a) & c), d, a, b, c, m[5], 12, 0x4787C62AU);
        UCM_MD5_STEP((d & a) | ((~d) & b), c, d, a, b, m[6], 17, 0xA8304613U);
        UCM_MD5_STEP((c & d) | ((~c) & a), b, c, d, a, m[7], 22, 0xFD469501U);
        UCM_MD5_STEP((b & c) | ((~b) & d), a, b, c, d, m[8], 7, 0x698098D8U);
        UCM_MD5_STEP((a & b) | ((~a) & c), d, a, b, c, m[9], 12, 0x8B44F7AFU);
        UCM_MD5_STEP((d & a) | ((~d) & b), c, d, a, b, m[10], 17, 0xFFFF5BB1U);
        UCM_MD5_STEP((c & d) | ((~c) & a), b, c, d, a, m[11], 22, 0x895CD7BEU);
        UCM_MD5_STEP((b & c) | ((~b) & d), a, b, c, d, m[12], 7, 0x6B901122U);
        UCM_MD5_STEP((a & b) | ((~a) & c), d, a, b, c, m[13], 12, 0xFD987193U);
        UCM_MD5_STEP((d & a) | ((~d) & b), c, d, a, b, m[14], 17, 0xA679438EU);
        UCM_MD5_STEP((c & d) | ((~c) & a), b, c, d, a, m[15], 22, 0x49B40821U);

        // Round 2
        UCM_MD5_STEP((d & b) | ((~d) & c), a, b, c, d, m[1], 5, 0xF61E2562U);
        UCM_MD5_STEP((c & a) | ((~c) & b), d, a, b, c, m[6], 9, 0xC040B340U);
        UCM_MD5_STEP((b & d) | ((~b) & a), c, d, a, b, m[11], 14, 0x265E5A51U);
        UCM_MD5_STEP((a & c) | ((~a) & d), b, c, d, a, m[0], 20, 0xE9B6C7AAU);
        UCM_MD5_STEP((d & b) | ((~d) & c), a, b, c, d, m[5], 5, 0xD62F105DU);
        UCM_MD5_STEP((c & a) | ((~c) & b), d, a, b, c, m[10], 9, 0x02441453U);
        UCM_MD5_STEP((b & d) | ((~b) & a), c, d, a, b, m[15], 14, 0xD8A1E681U);
        UCM_MD5_STEP((a & c) | ((~a) & d), b, c, d, a, m[4], 20, 0xE7D3FBC8U);
        UCM_MD5_STEP((d & b) | ((~d) & c), a, b, c, d, m[9], 5, 0x21E1CDE6U);
        UCM_MD5_STEP((c & a) | ((~c) & b), d, a, b, c, m[14], 9, 0xC33707D6U);
        UCM_MD5_STEP((b & d) | ((~b) & a), c, d, a, b, m[3], 14, 0xF4D50D87U);
        UCM_MD5_STEP((a & c) | ((~a) & d), b, c, d, a, m[8], 20, 0x455A14EDU);
        UCM_MD5_STEP((d & b) | ((~d) & c), a, b, c, d, m[13], 5, 0xA9E3E905U);
        UCM_MD5_STEP((c & a) | ((~c) & b), d, a, b, c, m[2], 9, 0xFCEFA3F8U);
        UCM_MD5_STEP((b & d) | ((~b) & a), c, d, a, b, m[7], 14, 0x676F02D9U);
        UCM_MD5_STEP((a & c) | ((~a) & d), b, c, d, a, m[12], 20, 0x8D2A4C8AU);

        // Round 3
        UCM_MD5_STEP(b ^ c ^ d, a, b, c, d, m[5], 4, 0xFFFA3942U);
        UCM_MD5_STEP(a ^ b ^ c, d, a, b, c, m[8], 11, 0x8771F681U);
        UCM_MD5_STEP(d ^ a ^ b, c, d, a, b, m[11], 16, 0x6D9D6122U);
        UCM_MD5_STEP(c ^ d ^ a, b, c, d, a, m[14], 23, 0xFDE5380CU);
        UCM_MD5_STEP(b ^ c ^ d, a, b, c, d, m[1], 4, 0xA4BEEA44U);
        UCM_MD5_STEP(a ^ b ^ c, d, a, b, c, m[4], 11, 0x4BDECFA9U);
        UCM_MD5_STEP(d ^ a ^ b, c, d, a, b, m[7], 16, 0xF6BB4B60U);
        UCM_MD5_STEP(c ^ d ^ a, b, c, d, a, m[10], 23, 0xBEBFBC70U);
        UCM_MD5_STEP(b ^ c ^ d, a, b, c, d, m[13], 4, 0x289B7EC6U);
        UCM_MD5_STEP(a ^ b ^ c, d, a, b, c, m[0], 11, 0xEAA127FAU);
        UCM_MD5_STEP(d ^ a ^ b, c, d, a, b, m[3], 16, 0xD4EF3085U);
        UCM_MD5_STEP(c ^ d ^ a, b, c, d, a, m[6], 23, 0x04881D05U);
        UCM_MD5_STEP(b ^ c ^ d, a, b, c, d, m[9], 4, 0xD9D4D039U);
        UCM_MD5_STEP(a ^ b ^ c, d, a, b, c, m[12], 11, 0xE6DB99E5U);
        UCM_MD5_STEP(d ^ a ^ b, c, d, a, b, m[15], 16, 0x1FA27CF8U);
        UCM_MD5_STEP(c ^ d ^ a, b, c, d, a, m[2], 23, 0xC4AC5665U);

        // Round 4
        UCM_MD5_STEP(c ^ (b | (~d)), a, b, c, d, m[0], 6, 0xF4292244U);
        UCM_MD5_STEP(b ^ (a | (~c)), d, a, b, c, m[7], 10, 0x432AFF97U);
        UCM_MD5_STEP(a ^ (d | (~b)), c, d, a, b, m[14], 15, 0xAB9423A7U);
        UCM_MD5_STEP(d ^ (c | (~a)), b, c, d, a, m[5], 21, 0xFC93A039U);
        UCM_MD5_STEP(c ^ (b | (~d)), a, b, c, d, m[12], 6, 0x655B59C3U);
        UCM_MD5_STEP(b ^ (a | (~c)), d, a, b, c, m[3], 10, 0x8F0CCC92U);
        UCM_MD5_STEP(a ^ (d | (~b)), c, d, a, b, m[10], 15, 0xFFEFF47DU);
        UCM_MD5_STEP(d ^ (c | (~a)), b, c, d, a, m[1], 21, 0x85845DD1U);
        UCM_MD5_STEP(c ^ (b | (~d)), a, b, c, d, m[8], 6, 0x6FA87E4FU);
        UCM_MD5_STEP(b ^ (a | (~c)), d, a, b, c, m[15], 10, 0xFE2CE6E0U);
        UCM_MD5_STEP(a ^ (d | (~b)), c, d, a, b, m[6], 15, 0xA3014314U);
        UCM_MD5_STEP(d ^ (c | (~a)), b, c, d, a, m[13], 21, 0x4E0811A1U);
        UCM_MD5_STEP(c ^ (b | (~d)), a, b, c, d, m[4], 6, 0xF7537E82U);
        UCM_MD5_STEP(b ^ (a | (~c)), d, a, b, c, m[11], 10, 0xBD3AF235U);
        UCM_MD5_STEP(a ^ (d | (~b)), c, d, a, b, m[2], 15, 0x2AD7D2BBU);
        UCM_MD5_STEP(d ^ (c | (~a)), b, c, d, a, m[9], 21, 0xEB86D391U);

#undef UCM_MD5_STEP

        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
    }

    void Update(const uint8_t* data, size_t len) noexcept
    {
        if (len == 0) { return; }
        totalBytes += len;
        size_t offset = 0;
        if (bufferLen > 0) {
            const size_t take = std::min(len, 64 - bufferLen);
            std::memcpy(buffer + bufferLen, data, take);
            bufferLen += take;
            offset += take;
            if (bufferLen == 64) {
                Transform(h, buffer);
                bufferLen = 0;
            }
        }
        while (offset + 64 <= len) {
            Transform(h, data + offset);
            offset += 64;
        }
        if (offset < len) {
            bufferLen = len - offset;
            std::memcpy(buffer, data + offset, bufferLen);
        }
    }

    void Final(uint8_t digest[16]) noexcept
    {
        const uint64_t totalBits = totalBytes * 8ULL;
        uint8_t pad[64]{};
        pad[0] = 0x80U;
        const size_t padLen = (bufferLen < 56) ? (56 - bufferLen) : (120 - bufferLen);
        Update(pad, padLen);

        uint8_t lenBytes[8];
        StoreLe64(lenBytes, totalBits);
        Update(lenBytes, 8);

        for (size_t i = 0; i < 4; ++i) { StoreLe32(digest + i * 4, h[i]); }
    }
};

// Self-contained MurmurHash3_x64_128 for high-throughput non-cryptographic block hashing.
inline uint64_t Fmix64(uint64_t k) noexcept
{
    k ^= k >> 33U;
    k *= 0xFF51AFD7ED558CCDULL;
    k ^= k >> 33U;
    k *= 0xC4CEB9FE1A85EC53ULL;
    k ^= k >> 33U;
    return k;
}

inline void MurmurHash3X64128(const uint8_t* data, size_t len, uint64_t seed1, uint64_t seed2,
                              uint64_t& out1, uint64_t& out2) noexcept
{
    static constexpr uint64_t c1 = 0x87C37B91114253D5ULL;
    static constexpr uint64_t c2 = 0x4CF5AD432745937FULL;

    uint64_t h1 = seed1;
    uint64_t h2 = seed2;
    const size_t nblocks = len / 16;

    for (size_t i = 0; i < nblocks; ++i) {
        uint64_t k1 = LoadLe64(data + i * 16);
        uint64_t k2 = LoadLe64(data + i * 16 + 8);

        k1 *= c1;
        k1 = Rotl64(k1, 31);
        k1 *= c2;
        h1 ^= k1;
        h1 = Rotl64(h1, 27);
        h1 += h2;
        h1 = h1 * 5 + 0x52DCE729U;

        k2 *= c2;
        k2 = Rotl64(k2, 33);
        k2 *= c1;
        h2 ^= k2;
        h2 = Rotl64(h2, 31);
        h2 += h1;
        h2 = h2 * 5 + 0x38495AB5U;
    }

    const uint8_t* tail = data + nblocks * 16;
    uint64_t k1 = 0;
    uint64_t k2 = 0;
    switch (len & 15U) {
        case 15: k2 ^= static_cast<uint64_t>(tail[14]) << 48U; [[fallthrough]];
        case 14: k2 ^= static_cast<uint64_t>(tail[13]) << 40U; [[fallthrough]];
        case 13: k2 ^= static_cast<uint64_t>(tail[12]) << 32U; [[fallthrough]];
        case 12: k2 ^= static_cast<uint64_t>(tail[11]) << 24U; [[fallthrough]];
        case 11: k2 ^= static_cast<uint64_t>(tail[10]) << 16U; [[fallthrough]];
        case 10: k2 ^= static_cast<uint64_t>(tail[9]) << 8U; [[fallthrough]];
        case 9:
            k2 ^= static_cast<uint64_t>(tail[8]);
            k2 *= c2;
            k2 = Rotl64(k2, 33);
            k2 *= c1;
            h2 ^= k2;
            [[fallthrough]];
        case 8: k1 ^= static_cast<uint64_t>(tail[7]) << 56U; [[fallthrough]];
        case 7: k1 ^= static_cast<uint64_t>(tail[6]) << 48U; [[fallthrough]];
        case 6: k1 ^= static_cast<uint64_t>(tail[5]) << 40U; [[fallthrough]];
        case 5: k1 ^= static_cast<uint64_t>(tail[4]) << 32U; [[fallthrough]];
        case 4: k1 ^= static_cast<uint64_t>(tail[3]) << 24U; [[fallthrough]];
        case 3: k1 ^= static_cast<uint64_t>(tail[2]) << 16U; [[fallthrough]];
        case 2: k1 ^= static_cast<uint64_t>(tail[1]) << 8U; [[fallthrough]];
        case 1:
            k1 ^= static_cast<uint64_t>(tail[0]);
            k1 *= c1;
            k1 = Rotl64(k1, 31);
            k1 *= c2;
            h1 ^= k1;
            [[fallthrough]];
        default: break;
    }

    h1 ^= static_cast<uint64_t>(len);
    h2 ^= static_cast<uint64_t>(len);
    h1 += h2;
    h2 += h1;
    h1 = Fmix64(h1);
    h2 = Fmix64(h2);
    h1 += h2;
    h2 += h1;

    out1 = h1;
    out2 = h2;
}

bool ExtractTokensU32(PyObject* seqObj, size_t startIndex, size_t endIndex,
                      std::vector<uint8_t>& outLeBytes)
{
    // Unwrap vLLM's ConstantList (which holds the backing Python list in _x)
    // to avoid PySequence_Fast copying all 512K items through __iter__.
    PyObject* unwrapped = nullptr;
    if (!PyList_Check(seqObj) && !PyTuple_Check(seqObj)) {
        PyObject* inner = PyObject_GetAttrString(seqObj, "_x");
        if (inner != nullptr) {
            if (PyList_Check(inner) || PyTuple_Check(inner)) {
                unwrapped = inner;
                seqObj = inner;
            } else {
                Py_DECREF(inner);
            }
        } else {
            PyErr_Clear();
        }
    }

    const size_t count = endIndex - startIndex;
    outLeBytes.resize(count * sizeof(uint32_t));
    uint8_t* dstBytes = outLeBytes.data();

    auto writeItem = [dstBytes](size_t idx, PyObject* item) noexcept -> bool {
        if (!Py_IS_TYPE(item, &PyLong_Type)) {
            if (!PyLong_Check(item) || PyBool_Check(item)) { return false; }
        }
        const unsigned long long val = PyLong_AsUnsignedLongLong(item);
        if ((val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) ||
            val > 0xFFFFFFFFULL) {
            PyErr_Clear();
            return false;
        }
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        const uint32_t v32 = static_cast<uint32_t>(val);
        std::memcpy(dstBytes + idx * 4, &v32, sizeof(v32));
#else
        StoreLe32(dstBytes + idx * 4, static_cast<uint32_t>(val));
#endif
        return true;
    };

    bool ok = false;
    if (PyList_Check(seqObj)) {
        const Py_ssize_t n = PyList_GET_SIZE(seqObj);
        if (endIndex <= static_cast<size_t>(n)) {
            ok = true;
            for (size_t i = 0; i < count; ++i) {
                if (!writeItem(i,
                               PyList_GET_ITEM(seqObj, static_cast<Py_ssize_t>(startIndex + i)))) {
                    ok = false;
                    break;
                }
            }
        }
    } else if (PyTuple_Check(seqObj)) {
        const Py_ssize_t n = PyTuple_GET_SIZE(seqObj);
        if (endIndex <= static_cast<size_t>(n)) {
            ok = true;
            for (size_t i = 0; i < count; ++i) {
                if (!writeItem(i,
                               PyTuple_GET_ITEM(seqObj, static_cast<Py_ssize_t>(startIndex + i)))) {
                    ok = false;
                    break;
                }
            }
        }
    } else {
        // Slice only [startIndex, endIndex) before materializing a fast sequence;
        // calling PySequence_Fast on the whole 512K custom sequence would copy
        // every token on every 1-block incremental decode hash.
        PyObject* sliced = PySequence_GetSlice(seqObj, static_cast<Py_ssize_t>(startIndex),
                                               static_cast<Py_ssize_t>(endIndex));
        if (sliced != nullptr) {
            PyObject* fast = PySequence_Fast(sliced, "token_ids slice must be a sequence");
            Py_DECREF(sliced);
            if (fast != nullptr) {
                const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
                PyObject** items = PySequence_Fast_ITEMS(fast);
                ok = (static_cast<size_t>(n) == count);
                for (size_t i = 0; ok && i < count; ++i) { ok = writeItem(i, items[i]); }
                Py_DECREF(fast);
            } else {
                PyErr_Clear();
            }
        } else {
            PyErr_Clear();
        }
    }

    Py_XDECREF(unwrapped);
    return ok;
}

py::object HashBlockTokensU32(const py::bytes& metaBytes, const py::bytes& parentHash,
                              const py::object& tokenIds, size_t startIndex, size_t endIndex,
                              size_t blockSize, const std::string& algo)
{
    if (blockSize == 0) { throw py::value_error("block_size must be positive."); }
    if (endIndex < startIndex || (endIndex - startIndex) % blockSize != 0) {
        throw py::value_error("token slice length must be a multiple of block_size.");
    }
    const bool useMmh3 = (algo == "mmh3");
    if (!useMmh3 && algo != "md5") {
        throw py::value_error("Unsupported block hash algorithm: " + algo);
    }
    const size_t numBlocks = (endIndex - startIndex) / blockSize;
    if (numBlocks == 0) { return py::list(); }

    char* metaPtr = nullptr;
    Py_ssize_t metaLen = 0;
    if (PyBytes_AsStringAndSize(metaBytes.ptr(), &metaPtr, &metaLen) != 0) {
        throw py::error_already_set();
    }
    char* parentPtr = nullptr;
    Py_ssize_t parentLen = 0;
    if (PyBytes_AsStringAndSize(parentHash.ptr(), &parentPtr, &parentLen) != 0) {
        throw py::error_already_set();
    }

    std::vector<uint8_t> tokenLeBytes;
    if (!ExtractTokensU32(tokenIds.ptr(), startIndex, endIndex, tokenLeBytes)) {
        return py::none();
    }

    std::vector<uint8_t> initialParent(reinterpret_cast<const uint8_t*>(parentPtr),
                                       reinterpret_cast<const uint8_t*>(parentPtr) + parentLen);
    std::vector<uint8_t> digests(numBlocks * 16);
    const size_t blockBytes = blockSize * sizeof(uint32_t);

    {
        // Keep the GIL held: hashing 1 block takes <1 us and 4096 blocks <0.5 ms
        // (mmh3). Releasing the GIL inside EngineCore's scheduler loop lets
        // background ZMQ/deserialization threads preempt it for 10-65 ms.
        if (useMmh3) {
            uint64_t seed1 = 0;
            uint64_t seed2 = 0;
            MurmurHash3X64128(reinterpret_cast<const uint8_t*>(metaPtr),
                              static_cast<size_t>(metaLen), 0ULL, 0ULL, seed1, seed2);

            std::vector<uint8_t> blockBuf(std::max(initialParent.size(), size_t(16)) + blockBytes);
            std::array<uint8_t, 16> curDigest{};
            const uint8_t* prevPtr = initialParent.data();
            size_t prevLen = initialParent.size();

            for (size_t b = 0; b < numBlocks; ++b) {
                std::memcpy(blockBuf.data(), prevPtr, prevLen);
                std::memcpy(blockBuf.data() + prevLen, tokenLeBytes.data() + b * blockBytes,
                            blockBytes);
                uint64_t h1 = 0;
                uint64_t h2 = 0;
                MurmurHash3X64128(blockBuf.data(), prevLen + blockBytes, seed1, seed2, h1, h2);
                StoreLe64(curDigest.data(), h1);
                StoreLe64(curDigest.data() + 8, h2);
                std::memcpy(digests.data() + b * 16, curDigest.data(), 16);
                prevPtr = curDigest.data();
                prevLen = 16;
            }
        } else {
            Md5State baseState;
            baseState.Update(reinterpret_cast<const uint8_t*>(metaPtr),
                             static_cast<size_t>(metaLen));

            std::array<uint8_t, 16> curDigest{};
            const uint8_t* prevPtr = initialParent.data();
            size_t prevLen = initialParent.size();

            for (size_t b = 0; b < numBlocks; ++b) {
                Md5State st = baseState;
                st.Update(prevPtr, prevLen);
                st.Update(tokenLeBytes.data() + b * blockBytes, blockBytes);
                st.Final(curDigest.data());
                std::memcpy(digests.data() + b * 16, curDigest.data(), 16);
                prevPtr = curDigest.data();
                prevLen = 16;
            }
        }
    }

    PyObject* result = PyList_New(static_cast<Py_ssize_t>(numBlocks));
    if (result == nullptr) { throw py::error_already_set(); }
    for (size_t b = 0; b < numBlocks; ++b) {
        PyObject* item =
            PyBytes_FromStringAndSize(reinterpret_cast<const char*>(digests.data() + b * 16), 16);
        if (item == nullptr) {
            Py_DECREF(result);
            throw py::error_already_set();
        }
        PyList_SET_ITEM(result, static_cast<Py_ssize_t>(b), item);
    }
    return py::reinterpret_steal<py::object>(result);
}

}  // namespace

}  // namespace UC::Hasher

PYBIND11_MODULE(ucmhasher, module)
{
    module.attr("project") = UCM_PROJECT_NAME;
    module.attr("version") = UCM_PROJECT_VERSION;
    module.attr("commit_id") = UCM_COMMIT_ID;
    module.attr("build_type") = UCM_BUILD_TYPE;
    module.def("hash_block_tokens_u32", &UC::Hasher::HashBlockTokensU32, py::arg("meta_bytes"),
               py::arg("parent_hash"), py::arg("token_ids"), py::arg("start_index"),
               py::arg("end_index"), py::arg("block_size"), py::arg("algo") = "md5");
}
