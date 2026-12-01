#include <acl/acl.h>
#include "platform_runtime.h"

namespace ucm_compact_copy {
void Launch(void* stream, void* stagingBuffer, void* kvAddresses, void* chunks, uint32_t rowCount,
            uint32_t chunksPerBlock, uint32_t tensorCount, uint64_t shardSize, uint32_t usedCores,
            bool isScatter);
}  // namespace ucm_compact_copy

namespace UC::ScatterStore {
namespace {

Status AclStatus(aclError code, const char* operation)
{
    if (code == ACL_SUCCESS) { return Status::OK(); }
    const auto* recent = aclGetRecentErrMsg();
    return Status::Error(fmt::format("{} failed({}): {}", operation, code,
                                     recent != nullptr ? recent : "no recent ACL message"));
}

class AscendPlatformRuntime final : public PlatformRuntime {
public:
    const char* Name() const override { return "ascend"; }

    Status SetDevice(int32_t deviceId) override
    {
        return AclStatus(aclrtSetDevice(deviceId), "aclrtSetDevice");
    }

    Status AllocateDevice(void** data, size_t bytes, bool zero) override
    {
        auto status =
            AclStatus(aclrtMalloc(data, bytes, ACL_MEM_TYPE_HIGH_BAND_WIDTH), "aclrtMalloc");
        if (status.Success() && zero) {
            status = AclStatus(aclrtMemset(*data, bytes, 0, bytes), "aclrtMemset");
            if (status.Failure()) {
                (void)aclrtFree(*data);
                *data = nullptr;
            }
        }
        return status;
    }

    void FreeDevice(void* data) override
    {
        if (data != nullptr) { (void)aclrtFree(data); }
    }

    Status AllocateHost(void** data, size_t bytes) override
    {
        return AclStatus(aclrtMallocHost(data, bytes), "aclrtMallocHost");
    }

    void FreeHost(void* data) override
    {
        if (data != nullptr) { (void)aclrtFreeHost(data); }
    }

    Status CreateStream(StreamHandle* stream) override
    {
        return AclStatus(aclrtCreateStream(reinterpret_cast<aclrtStream*>(stream)),
                         "aclrtCreateStream");
    }

    void DestroyStream(StreamHandle stream) override
    {
        if (stream != nullptr) { (void)aclrtDestroyStream(static_cast<aclrtStream>(stream)); }
    }

    Status SynchronizeStream(StreamHandle stream) override
    {
        return AclStatus(aclrtSynchronizeStream(static_cast<aclrtStream>(stream)),
                         "aclrtSynchronizeStream");
    }

    Status CreateEvent(EventHandle* event, bool timing) override
    {
        (void)timing;
        return AclStatus(aclrtCreateEvent(reinterpret_cast<aclrtEvent*>(event)),
                         "aclrtCreateEvent");
    }

    void DestroyEvent(EventHandle event) override
    {
        if (event != nullptr) { (void)aclrtDestroyEvent(static_cast<aclrtEvent>(event)); }
    }

    Status RecordEvent(EventHandle event, StreamHandle stream) override
    {
        return AclStatus(
            aclrtRecordEvent(static_cast<aclrtEvent>(event), static_cast<aclrtStream>(stream)),
            "aclrtRecordEvent");
    }

    Status SynchronizeEvent(EventHandle event) override
    {
        return AclStatus(aclrtSynchronizeEvent(static_cast<aclrtEvent>(event)),
                         "aclrtSynchronizeEvent");
    }

    Status WaitEvent(StreamHandle stream, EventHandle event) override
    {
        return AclStatus(
            aclrtStreamWaitEvent(static_cast<aclrtStream>(stream), static_cast<aclrtEvent>(event)),
            "aclrtStreamWaitEvent");
    }

    Status EventElapsedTime(float* milliseconds, EventHandle start, EventHandle end) override
    {
        return AclStatus(aclrtEventElapsedTime(milliseconds, static_cast<aclrtEvent>(start),
                                               static_cast<aclrtEvent>(end)),
                         "aclrtEventElapsedTime");
    }

    Status CopyHostToDevice(void* destination, size_t destinationBytes, const void* source,
                            size_t bytes, StreamHandle stream) override
    {
        if (bytes > destinationBytes) {
            return Status::InvalidParam("host-to-device copy exceeds destination({}/{})", bytes,
                                        destinationBytes);
        }
        if (stream == nullptr) {
            return AclStatus(aclrtMemcpy(destination, destinationBytes, source, bytes,
                                         ACL_MEMCPY_HOST_TO_DEVICE),
                             "aclrtMemcpy");
        }
        return AclStatus(
            aclrtMemcpyAsync(destination, destinationBytes, source, bytes,
                             ACL_MEMCPY_HOST_TO_DEVICE, static_cast<aclrtStream>(stream)),
            "aclrtMemcpyAsync");
    }

    Status LaunchCompactCopy(StreamHandle stream, void* stagingBuffer, void* kvAddresses,
                             void* chunks, uint32_t rowCount, uint32_t chunksPerBlock,
                             uint32_t tensorCount, uint64_t shardSize, uint32_t usedWorkers,
                             bool isScatter) override
    {
        if (usedWorkers == 0 || rowCount == 0 || chunksPerBlock == 0) { return Status::OK(); }
        ucm_compact_copy::Launch(stream, stagingBuffer, kvAddresses, chunks, rowCount,
                                 chunksPerBlock, tensorCount, shardSize, usedWorkers, isScatter);
        return Status::OK();
    }
};

}  // namespace

std::shared_ptr<PlatformRuntime> CreatePlatformRuntime()
{
    return std::make_shared<AscendPlatformRuntime>();
}

}  // namespace UC::ScatterStore
