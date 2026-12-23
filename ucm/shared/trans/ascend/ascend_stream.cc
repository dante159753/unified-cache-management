/**
 * MIT License
 *
 * Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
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
 * */
#include "ascend_stream.h"
#include <algorithm>
#include <vector>

namespace UC::Trans {

AscendStream::~AscendStream()
{
    if (cbThread_.joinable()) {
        auto tid = cbThread_.native_handle();
        (void)aclrtUnSubscribeReport(tid, stream_);
        stop_ = true;
        cbThread_.join();
    }
    if (stream_) {
        (void)aclrtDestroyStream(stream_);
        stream_ = nullptr;
    }
}

Status AscendStream::Setup()
{
#ifdef UCM_ASCEND_HAS_MEMCPY_BATCH_ASYNC
    (void)aclrtGetDevice(&deviceId_);
#endif
    auto ret =
        aclrtCreateStreamWithConfig(&stream_, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC);
    if (ret != ACL_SUCCESS) [[unlikely]] { return Status{ret, std::to_string(ret)}; }
    cbThread_ = std::thread([this] {
        while (!this->stop_) { (void)aclrtProcessReport(10); }
    });
    auto tid = cbThread_.native_handle();
    ret = aclrtSubscribeReport(tid, stream_);
    if (ret != ACL_SUCCESS) [[unlikely]] { return Status{ret, std::to_string(ret)}; }
    return Status::OK();
}

Status AscendStream::DeviceToHost(void* device, void* host, size_t size)
{
    auto ret = aclrtMemcpy(host, size, device, size, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret == ACL_SUCCESS) { return Status::OK(); }
    return Status{ret, std::to_string(ret)};
}

Status AscendStream::DeviceToHost(void* device[], void* host[], size_t size, size_t number)
{
    auto s = DeviceToHostAsync(device, host, size, number);
    if (s.Failure()) [[unlikely]] { return s; }
    return Synchronized();
}

Status AscendStream::DeviceToHost(void* device[], void* host, size_t size, size_t number)
{
    auto s = DeviceToHostAsync(device, host, size, number);
    if (s.Failure()) [[unlikely]] { return s; }
    return Synchronized();
}

Status AscendStream::DeviceToHostAsync(void* device, void* host, size_t size)
{
    auto ret = aclrtMemcpyAsync(host, size, device, size, ACL_MEMCPY_DEVICE_TO_HOST, stream_);
    if (ret == ACL_SUCCESS) { return Status::OK(); }
    return Status{ret, std::to_string(ret)};
}

Status AscendStream::DeviceToHostAsync(void* device[], void* host[], size_t size, size_t number)
{
    for (size_t i = 0; i < number; i++) {
        auto s = DeviceToHostAsync(device[i], host[i], size);
        if (s.Failure()) [[unlikely]] { return s; }
    }
    return Status::OK();
}

Status AscendStream::DeviceToHostAsync(void* device[], void* host, size_t size, size_t number)
{
    for (size_t i = 0; i < number; i++) {
        auto pHost = (void*)(((int8_t*)host) + size * i);
        auto s = DeviceToHostAsync(device[i], pHost, size);
        if (s.Failure()) [[unlikely]] { return s; }
    }
    return Status::OK();
}

Status AscendStream::DeviceToHostAsync(void* device[], void* host, const std::vector<size_t>& sizes)
{
#ifdef UCM_ASCEND_HAS_MEMCPY_BATCH_ASYNC
    if (sizes.size() <= 1) { return Stream::DeviceToHostAsync(device, host, sizes); }
    thread_local std::vector<void*> srcs;
    thread_local std::vector<void*> dsts;
    thread_local std::vector<size_t> validSizes;
    srcs.clear();
    dsts.clear();
    validSizes.clear();
    size_t offset = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] != 0 && device[i] != nullptr) {
            srcs.push_back(device[i]);
            dsts.push_back(static_cast<void*>(static_cast<int8_t*>(host) + offset));
            validSizes.push_back(sizes[i]);
        }
        offset += sizes[i];
    }
    return MemcpyBatchAsync(srcs.data(), dsts.data(), validSizes.data(), validSizes.size(),
                            ACL_MEMCPY_DEVICE_TO_HOST);
#else
    return Stream::DeviceToHostAsync(device, host, sizes);
#endif
}

Status AscendStream::HostToDevice(void* host, void* device, size_t size)
{
    auto ret = aclrtMemcpy(device, size, host, size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret == ACL_SUCCESS) { return Status::OK(); }
    return Status{ret, std::to_string(ret)};
}

Status AscendStream::HostToDevice(void* host[], void* device[], size_t size, size_t number)
{
    auto s = HostToDeviceAsync(host, device, size, number);
    if (s.Failure()) [[unlikely]] { return s; }
    return Synchronized();
}

Status AscendStream::HostToDevice(void* host, void* device[], size_t size, size_t number)
{
    auto s = HostToDeviceAsync(host, device, size, number);
    if (s.Failure()) [[unlikely]] { return s; }
    return Synchronized();
}

Status AscendStream::HostToDeviceAsync(void* host, void* device, size_t size)
{
    auto ret = aclrtMemcpyAsync(device, size, host, size, ACL_MEMCPY_HOST_TO_DEVICE, stream_);
    if (ret == ACL_SUCCESS) { return Status::OK(); }
    return Status{ret, std::to_string(ret)};
}

Status AscendStream::HostToDeviceAsync(void* host[], void* device[], size_t size, size_t number)
{
    for (size_t i = 0; i < number; i++) {
        auto s = HostToDeviceAsync(host[i], device[i], size);
        if (s.Failure()) [[unlikely]] { return s; }
    }
    return Status::OK();
}

Status AscendStream::HostToDeviceAsync(void* host, void* device[], size_t size, size_t number)
{
    for (size_t i = 0; i < number; i++) {
        auto pHost = (void*)(((int8_t*)host) + size * i);
        auto s = HostToDeviceAsync(pHost, device[i], size);
        if (s.Failure()) [[unlikely]] { return s; }
    }
    return Status::OK();
}

Status AscendStream::HostToDeviceAsync(void* host, void* device[], const std::vector<size_t>& sizes)
{
#ifdef UCM_ASCEND_HAS_MEMCPY_BATCH_ASYNC
    if (sizes.size() <= 1) { return Stream::HostToDeviceAsync(host, device, sizes); }
    thread_local std::vector<void*> srcs;
    thread_local std::vector<void*> dsts;
    thread_local std::vector<size_t> validSizes;
    srcs.clear();
    dsts.clear();
    validSizes.clear();
    size_t offset = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] != 0 && device[i] != nullptr) {
            srcs.push_back(static_cast<void*>(static_cast<int8_t*>(host) + offset));
            dsts.push_back(device[i]);
            validSizes.push_back(sizes[i]);
        }
        offset += sizes[i];
    }
    return MemcpyBatchAsync(srcs.data(), dsts.data(), validSizes.data(), validSizes.size(),
                            ACL_MEMCPY_HOST_TO_DEVICE);
#else
    return Stream::HostToDeviceAsync(host, device, sizes);
#endif
}

Status AscendStream::HostToDeviceBatchAsync(void* const* srcs, void* const* dsts,
                                            const size_t* sizes, size_t count)
{
#ifdef UCM_ASCEND_HAS_MEMCPY_BATCH_ASYNC
    return MemcpyBatchAsync(srcs, dsts, sizes, count, ACL_MEMCPY_HOST_TO_DEVICE);
#else
    return Stream::HostToDeviceBatchAsync(srcs, dsts, sizes, count);
#endif
}

Status AscendStream::DeviceToHostBatchAsync(void* const* srcs, void* const* dsts,
                                            const size_t* sizes, size_t count)
{
#ifdef UCM_ASCEND_HAS_MEMCPY_BATCH_ASYNC
    return MemcpyBatchAsync(srcs, dsts, sizes, count, ACL_MEMCPY_DEVICE_TO_HOST);
#else
    return Stream::DeviceToHostBatchAsync(srcs, dsts, sizes, count);
#endif
}

#ifdef UCM_ASCEND_HAS_MEMCPY_BATCH_ASYNC
Status AscendStream::MemcpyBatchAsync(void* const* srcs, void* const* dsts, const size_t* sizes,
                                      size_t count, aclrtMemcpyKind kind)
{
    if (count == 0) { return Status::OK(); }
    if (count == 1) {
        if (sizes[0] == 0 || srcs[0] == nullptr || dsts[0] == nullptr) { return Status::OK(); }
        auto ret = aclrtMemcpyAsync(dsts[0], sizes[0], srcs[0], sizes[0], kind, stream_);
        if (ret == ACL_SUCCESS) { return Status::OK(); }
        return Status{ret, std::to_string(ret)};
    }
    int32_t devId = deviceId_;
    if (devId < 0) [[unlikely]] {
        auto devRet = aclrtGetDevice(&devId);
        if (devRet != ACL_SUCCESS) [[unlikely]] {
            return Status{devRet, std::to_string(devRet)};
        }
        deviceId_ = devId;
    }
    aclrtMemLocation hostLoc = {};
    hostLoc.type = ACL_MEM_LOCATION_TYPE_HOST;
    hostLoc.id = 0;
    aclrtMemLocation devLoc = {};
    devLoc.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    devLoc.id = devId;

    aclrtMemcpyBatchAttr attr = {};
    if (kind == ACL_MEMCPY_HOST_TO_DEVICE) {
        attr.srcLoc = hostLoc;
        attr.dstLoc = devLoc;
    } else {
        attr.srcLoc = devLoc;
        attr.dstLoc = hostLoc;
    }

    thread_local std::vector<void*> batchSrcs;
    thread_local std::vector<void*> batchDsts;
    thread_local std::vector<size_t> batchSizes;
    batchSrcs.clear();
    batchDsts.clear();
    batchSizes.clear();
    batchSrcs.reserve(count);
    batchDsts.reserve(count);
    batchSizes.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (sizes[i] == 0 || srcs[i] == nullptr || dsts[i] == nullptr) { continue; }
        batchSrcs.push_back(srcs[i]);
        batchDsts.push_back(dsts[i]);
        batchSizes.push_back(sizes[i]);
    }
    const size_t validCount = batchSizes.size();
    if (validCount == 0) { return Status::OK(); }

    // Chunk at 256: stays well below CANN's 2048 ceiling and avoids the >=512
    // throughput drop observed on Ascend aclrtMemcpyBatchAsync.
    constexpr size_t kMaxMemcpyBatchCount = 256;
    size_t offset = 0;
    while (offset < validCount) {
        const size_t chunk = std::min(kMaxMemcpyBatchCount, validCount - offset);
        if (chunk == 1) {
            auto ret = aclrtMemcpyAsync(batchDsts[offset], batchSizes[offset], batchSrcs[offset],
                                        batchSizes[offset], kind, stream_);
            if (ret != ACL_SUCCESS) [[unlikely]] { return Status{ret, std::to_string(ret)}; }
        } else {
            size_t attrIdx = 0;
            size_t failIdx = 0;
            auto ret = aclrtMemcpyBatchAsync(batchDsts.data() + offset, batchSizes.data() + offset,
                                             batchSrcs.data() + offset, batchSizes.data() + offset,
                                             chunk, &attr, &attrIdx, 1, &failIdx, stream_);
            if (ret != ACL_SUCCESS) [[unlikely]] { return Status{ret, std::to_string(ret)}; }
        }
        offset += chunk;
    }
    return Status::OK();
}
#endif

Status AscendStream::DeviceToDevice(void* source, void* destination, size_t size)
{
    auto ret = aclrtMemcpy(destination, size, source, size, ACL_MEMCPY_DEVICE_TO_DEVICE);
    if (ret == ACL_SUCCESS) { return Status::OK(); }
    return Status{ret, std::to_string(ret)};
}

Status AscendStream::DeviceToDevice(void* source[], void* destination[], size_t size, size_t number)
{
    auto s = DeviceToDeviceAsync(source, destination, size, number);
    if (s.Failure()) [[unlikely]] { return s; }
    return Synchronized();
}

Status AscendStream::DeviceToDevice(void* source[], void* destination, size_t size, size_t number)
{
    auto s = DeviceToDeviceAsync(source, destination, size, number);
    if (s.Failure()) [[unlikely]] { return s; }
    return Synchronized();
}

Status AscendStream::DeviceToDeviceAsync(void* source, void* destination, size_t size)
{
    auto ret =
        aclrtMemcpyAsync(destination, size, source, size, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    if (ret == ACL_SUCCESS) { return Status::OK(); }
    return Status{ret, std::to_string(ret)};
}

Status AscendStream::DeviceToDeviceAsync(void* source[], void* destination[], size_t size,
                                         size_t number)
{
    for (size_t i = 0; i < number; i++) {
        auto s = DeviceToDeviceAsync(source[i], destination[i], size);
        if (s.Failure()) [[unlikely]] { return s; }
    }
    return Status::OK();
}

Status AscendStream::DeviceToDeviceAsync(void* source[], void* destination, size_t size,
                                         size_t number)
{
    for (size_t i = 0; i < number; i++) {
        auto pDestination = static_cast<void*>(static_cast<int8_t*>(destination) + size * i);
        auto s = DeviceToDeviceAsync(source[i], pDestination, size);
        if (s.Failure()) [[unlikely]] { return s; }
    }
    return Status::OK();
}

using Closure = std::function<void(bool)>;

static void Trampoline(void* data)
{
    auto c = static_cast<Closure*>(data);
    (*c)(true);
    delete c;
}

Status Trans::AscendStream::AppendCallback(std::function<void(bool)> cb)
{
    auto c = new (std::nothrow) Closure{std::move(cb)};
    if (!c) [[unlikely]] { return Status::Error("out of memory for appending callback"); }
    auto ret = aclrtLaunchCallback(Trampoline, (void*)c, ACL_CALLBACK_NO_BLOCK, stream_);
    if (ret != ACL_SUCCESS) [[unlikely]] {
        delete c;
        return Status{ret, std::to_string(ret)};
    }
    return Status::OK();
}

Status AscendStream::Synchronized()
{
    auto ret = aclrtSynchronizeStream(stream_);
    if (ret == ACL_SUCCESS) { return Status::OK(); }
    return Status{ret, std::to_string(ret)};
}

Status AscendStream::WaitEvent(const Event& event)
{
    if (!event.Valid()) { return Status::OK(); }
    auto ret = aclrtStreamWaitEvent(stream_, reinterpret_cast<aclrtEvent>(event.NativeHandle()));
    if (ret != ACL_SUCCESS) [[unlikely]] { return Status{ret, std::to_string(ret)}; }
    return Status::OK();
}

}  // namespace UC::Trans
