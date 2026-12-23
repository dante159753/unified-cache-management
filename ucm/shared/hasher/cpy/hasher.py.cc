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
#include <vector>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace UC::Hasher {

namespace {

inline uint32_t Rotl32(uint32_t x, uint32_t n) noexcept
{
    return (x << n) | (x >> (32U - n));
}

inline uint32_t LoadLe32(const uint8_t* p) noexcept
{
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8U) |
           (static_cast<uint32_t>(p[2]) << 16U) | (static_cast<uint32_t>(p[3]) << 24U);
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

// Self-contained RFC 1321 MD5 for zero-dependency parity with Python hashlib.md5.
struct Md5State {
    uint32_t h[4]{0x67452301U, 0xEFCDAB89U, 0x98BADCFEU, 0x10325476U};
    uint64_t totalBytes{0};
    uint8_t buffer[64]{};
    size_t bufferLen{0};

    static void Transform(uint32_t state[4], const uint8_t block[64]) noexcept
    {
        static constexpr uint32_t kShift[64] = {
            7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
            5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20,
            4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
            6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
        };
        static constexpr uint32_t kTable[64] = {
            0xD76AA478U, 0xE8C7B756U, 0x242070DBU, 0xC1BDCEEEU, 0xF57C0FAFU, 0x4787C62AU,
            0xA8304613U, 0xFD469501U, 0x698098D8U, 0x8B44F7AFU, 0xFFFF5BB1U, 0x895CD7BEU,
            0x6B901122U, 0xFD987193U, 0xA679438EU, 0x49B40821U, 0xF61E2562U, 0xC040B340U,
            0x265E5A51U, 0xE9B6C7AAU, 0xD62F105DU, 0x02441453U, 0xD8A1E681U, 0xE7D3FBC8U,
            0x21E1CDE6U, 0xC33707D6U, 0xF4D50D87U, 0x455A14EDU, 0xA9E3E905U, 0xFCEFA3F8U,
            0x676F02D9U, 0x8D2A4C8AU, 0xFFFA3942U, 0x8771F681U, 0x6D9D6122U, 0xFDE5380CU,
            0xA4BEEA44U, 0x4BDECFA9U, 0xF6BB4B60U, 0xBEBFBC70U, 0x289B7EC6U, 0xEAA127FAU,
            0xD4EF3085U, 0x04881D05U, 0xD9D4D039U, 0xE6DB99E5U, 0x1FA27CF8U, 0xC4AC5665U,
            0xF4292244U, 0x432AFF97U, 0xAB9423A7U, 0xFC93A039U, 0x655B59C3U, 0x8F0CCC92U,
            0xFFEFF47DU, 0x85845DD1U, 0x6FA87E4FU, 0xFE2CE6E0U, 0xA3014314U, 0x4E0811A1U,
            0xF7537E82U, 0xBD3AF235U, 0x2AD7D2BBU, 0xEB86D391U,
        };

        uint32_t m[16];
        for (size_t i = 0; i < 16; ++i) {
            m[i] = LoadLe32(block + i * 4);
        }

        uint32_t a = state[0];
        uint32_t b = state[1];
        uint32_t c = state[2];
        uint32_t d = state[3];

        for (uint32_t i = 0; i < 64; ++i) {
            uint32_t f = 0;
            uint32_t g = 0;
            if (i < 16) {
                f = (b & c) | ((~b) & d);
                g = i;
            } else if (i < 32) {
                f = (d & b) | ((~d) & c);
                g = (5U * i + 1U) & 15U;
            } else if (i < 48) {
                f = b ^ c ^ d;
                g = (3U * i + 5U) & 15U;
            } else {
                f = c ^ (b | (~d));
                g = (7U * i) & 15U;
            }
            const uint32_t nextD = d;
            d = c;
            c = b;
            b = b + Rotl32(a + f + kTable[i] + m[g], kShift[i]);
            a = nextD;
        }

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

        for (size_t i = 0; i < 4; ++i) {
            StoreLe32(digest + i * 4, h[i]);
        }
    }
};

bool ExtractTokensU32(PyObject* seqObj, size_t startIndex, size_t endIndex,
                      std::vector<uint8_t>& outLeBytes)
{
    const size_t count = endIndex - startIndex;
    outLeBytes.resize(count * sizeof(uint32_t));

    auto writeItem = [&](size_t idx, PyObject* item) -> bool {
        if (!PyLong_Check(item) || PyBool_Check(item)) { return false; }
        const unsigned long long val = PyLong_AsUnsignedLongLong(item);
        if ((val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) ||
            val > 0xFFFFFFFFULL) {
            PyErr_Clear();
            return false;
        }
        StoreLe32(outLeBytes.data() + idx * 4, static_cast<uint32_t>(val));
        return true;
    };

    if (PyList_Check(seqObj)) {
        const Py_ssize_t n = PyList_GET_SIZE(seqObj);
        if (endIndex > static_cast<size_t>(n)) { return false; }
        for (size_t i = 0; i < count; ++i) {
            if (!writeItem(i, PyList_GET_ITEM(seqObj, static_cast<Py_ssize_t>(startIndex + i)))) {
                return false;
            }
        }
        return true;
    }
    if (PyTuple_Check(seqObj)) {
        const Py_ssize_t n = PyTuple_GET_SIZE(seqObj);
        if (endIndex > static_cast<size_t>(n)) { return false; }
        for (size_t i = 0; i < count; ++i) {
            if (!writeItem(i, PyTuple_GET_ITEM(seqObj, static_cast<Py_ssize_t>(startIndex + i)))) {
                return false;
            }
        }
        return true;
    }

    PyObject* fast = PySequence_Fast(seqObj, "token_ids must be a sequence");
    if (fast == nullptr) {
        PyErr_Clear();
        return false;
    }
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    PyObject** items = PySequence_Fast_ITEMS(fast);
    bool ok = endIndex <= static_cast<size_t>(n);
    for (size_t i = 0; ok && i < count; ++i) {
        ok = writeItem(i, items[startIndex + i]);
    }
    Py_DECREF(fast);
    return ok;
}

py::object HashBlockTokensU32(const py::bytes& metaBytes, const py::bytes& parentHash,
                              const py::object& tokenIds, size_t startIndex, size_t endIndex,
                              size_t blockSize)
{
    if (blockSize == 0) { throw py::value_error("block_size must be positive."); }
    if (endIndex < startIndex || (endIndex - startIndex) % blockSize != 0) {
        throw py::value_error("token slice length must be a multiple of block_size.");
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
        py::gil_scoped_release releaseGil;
        Md5State baseState;
        baseState.Update(reinterpret_cast<const uint8_t*>(metaPtr), static_cast<size_t>(metaLen));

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
               py::arg("end_index"), py::arg("block_size"));
}
