#ifndef UNIFIEDCACHE_SCATTER_PLATFORM_RUNTIME_H
#define UNIFIEDCACHE_SCATTER_PLATFORM_RUNTIME_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include "status/status.h"

namespace UC::ScatterStore {

using StreamHandle = void*;
using EventHandle = void*;

class PlatformRuntime {
public:
    virtual ~PlatformRuntime() = default;

    virtual const char* Name() const = 0;
    virtual Status SetDevice(int32_t deviceId) = 0;
    virtual Status AllocateDevice(void** data, size_t bytes, bool zero) = 0;
    virtual void FreeDevice(void* data) = 0;
    virtual Status AllocateHost(void** data, size_t bytes) = 0;
    virtual void FreeHost(void* data) = 0;

    virtual Status CreateStream(StreamHandle* stream) = 0;
    virtual void DestroyStream(StreamHandle stream) = 0;
    virtual Status SynchronizeStream(StreamHandle stream) = 0;
    virtual Status CreateEvent(EventHandle* event, bool timing = false) = 0;
    virtual void DestroyEvent(EventHandle event) = 0;
    virtual Status RecordEvent(EventHandle event, StreamHandle stream) = 0;
    virtual Status SynchronizeEvent(EventHandle event) = 0;
    virtual Status WaitEvent(StreamHandle stream, EventHandle event) = 0;
    virtual Status EventElapsedTime(float* milliseconds, EventHandle start, EventHandle end) = 0;

    virtual Status CopyHostToDevice(void* destination, size_t destinationBytes, const void* source,
                                    size_t bytes, StreamHandle stream) = 0;

    virtual Status LaunchCompactCopy(StreamHandle stream, void* stagingBuffer, void* kvAddresses,
                                     void* chunks, uint32_t rowCount, uint32_t chunksPerBlock,
                                     uint32_t tensorCount, uint64_t shardSize,
                                     uint32_t usedWorkers, bool isScatter) = 0;
};

std::shared_ptr<PlatformRuntime> CreatePlatformRuntime();

}  // namespace UC::ScatterStore

#endif
