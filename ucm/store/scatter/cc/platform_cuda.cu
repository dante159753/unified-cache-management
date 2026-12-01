#include <cstdint>
#include <cuda_runtime.h>
#include "platform_runtime.h"

namespace UC::ScatterStore {
namespace {

Status CudaStatus(cudaError_t code, const char* operation)
{
    if (code == cudaSuccess) { return Status::OK(); }
    return Status::Error(fmt::format("{} failed({}): {}", operation, static_cast<int>(code),
                                     cudaGetErrorString(code)));
}

__device__ void CopyBytes(const uint8_t* source, uint8_t* destination, uint64_t bytes)
{
    if (((reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(destination) | bytes) &
         (sizeof(uint4) - 1)) == 0) {
        const auto* vectorSource = reinterpret_cast<const uint4*>(source);
        auto* vectorDestination = reinterpret_cast<uint4*>(destination);
        const uint64_t vectors = bytes / sizeof(uint4);
        for (uint64_t offset = threadIdx.x; offset < vectors; offset += blockDim.x) {
            vectorDestination[offset] = vectorSource[offset];
        }
        return;
    }
    for (uint64_t offset = threadIdx.x; offset < bytes; offset += blockDim.x) {
        destination[offset] = source[offset];
    }
}

__global__ void CompactCopyKernel(uint8_t* stagingBuffer, const uint64_t* kvAddresses,
                                  const uint64_t* chunks, uint32_t rowCount,
                                  uint32_t chunksPerBlock, uint32_t tensorCount, uint64_t shardSize,
                                  bool isScatter)
{
    const uint32_t taskCount = rowCount * chunksPerBlock;
    for (uint32_t task = blockIdx.x; task < taskCount; task += gridDim.x) {
        const uint32_t row = task / chunksPerBlock;
        const uint32_t chunk = task - row * chunksPerBlock;
        const uint64_t chunkOffset = static_cast<uint64_t>(chunk) * 4;
        const uint32_t tensor = static_cast<uint32_t>(chunks[chunkOffset]);
        const uint64_t kvAddress = kvAddresses[static_cast<uint64_t>(row) * tensorCount + tensor];
        if (kvAddress == 0) { continue; }

        auto* staging =
            stagingBuffer + static_cast<uint64_t>(row) * shardSize + chunks[chunkOffset + 1];
        auto* tensorPtr = reinterpret_cast<uint8_t*>(kvAddress) + chunks[chunkOffset + 2];
        const uint64_t bytes = chunks[chunkOffset + 3];
        if (isScatter) {
            CopyBytes(staging, tensorPtr, bytes);
        } else {
            CopyBytes(tensorPtr, staging, bytes);
        }
    }
}

class CudaPlatformRuntime final : public PlatformRuntime {
public:
    const char* Name() const override { return "cuda"; }

    Status SetDevice(int32_t deviceId) override
    {
        return CudaStatus(cudaSetDevice(deviceId), "cudaSetDevice");
    }

    Status AllocateDevice(void** data, size_t bytes, bool zero) override
    {
        auto status = CudaStatus(cudaMalloc(data, bytes), "cudaMalloc");
        if (status.Success() && zero) {
            status = CudaStatus(cudaMemset(*data, 0, bytes), "cudaMemset");
            if (status.Failure()) {
                (void)cudaFree(*data);
                *data = nullptr;
            }
        }
        return status;
    }

    void FreeDevice(void* data) override
    {
        if (data != nullptr) { (void)cudaFree(data); }
    }

    Status AllocateHost(void** data, size_t bytes) override
    {
        return CudaStatus(cudaMallocHost(data, bytes), "cudaMallocHost");
    }

    void FreeHost(void* data) override
    {
        if (data != nullptr) { (void)cudaFreeHost(data); }
    }

    Status CreateStream(StreamHandle* stream) override
    {
        return CudaStatus(
            cudaStreamCreateWithFlags(reinterpret_cast<cudaStream_t*>(stream), cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags");
    }

    void DestroyStream(StreamHandle stream) override
    {
        if (stream != nullptr) { (void)cudaStreamDestroy(static_cast<cudaStream_t>(stream)); }
    }

    Status SynchronizeStream(StreamHandle stream) override
    {
        return CudaStatus(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)),
                          "cudaStreamSynchronize");
    }

    Status CreateEvent(EventHandle* event, bool timing) override
    {
        const unsigned int flags = timing ? cudaEventDefault : cudaEventDisableTiming;
        return CudaStatus(cudaEventCreateWithFlags(reinterpret_cast<cudaEvent_t*>(event), flags),
                          "cudaEventCreateWithFlags");
    }

    void DestroyEvent(EventHandle event) override
    {
        if (event != nullptr) { (void)cudaEventDestroy(static_cast<cudaEvent_t>(event)); }
    }

    Status RecordEvent(EventHandle event, StreamHandle stream) override
    {
        return CudaStatus(
            cudaEventRecord(static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(stream)),
            "cudaEventRecord");
    }

    Status SynchronizeEvent(EventHandle event) override
    {
        return CudaStatus(cudaEventSynchronize(static_cast<cudaEvent_t>(event)),
                          "cudaEventSynchronize");
    }

    Status WaitEvent(StreamHandle stream, EventHandle event) override
    {
        return CudaStatus(
            cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(event)),
            "cudaStreamWaitEvent");
    }

    Status EventElapsedTime(float* milliseconds, EventHandle start, EventHandle end) override
    {
        return CudaStatus(cudaEventElapsedTime(milliseconds, static_cast<cudaEvent_t>(start),
                                               static_cast<cudaEvent_t>(end)),
                          "cudaEventElapsedTime");
    }

    Status CopyHostToDevice(void* destination, size_t destinationBytes, const void* source,
                            size_t bytes, StreamHandle stream) override
    {
        if (bytes > destinationBytes) {
            return Status::InvalidParam("host-to-device copy exceeds destination({}/{})", bytes,
                                        destinationBytes);
        }
        if (stream == nullptr) {
            return CudaStatus(cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice),
                              "cudaMemcpy");
        }
        return CudaStatus(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice,
                                          static_cast<cudaStream_t>(stream)),
                          "cudaMemcpyAsync");
    }

    Status LaunchCompactCopy(StreamHandle stream, void* stagingBuffer, void* kvAddresses,
                             void* chunks, uint32_t rowCount, uint32_t chunksPerBlock,
                             uint32_t tensorCount, uint64_t shardSize, uint32_t usedWorkers,
                             bool isScatter) override
    {
        if (usedWorkers == 0 || rowCount == 0 || chunksPerBlock == 0) { return Status::OK(); }
        CompactCopyKernel<<<usedWorkers, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<uint8_t*>(stagingBuffer), static_cast<const uint64_t*>(kvAddresses),
            static_cast<const uint64_t*>(chunks), rowCount, chunksPerBlock, tensorCount, shardSize,
            isScatter);
        return CudaStatus(cudaGetLastError(), "CompactCopyKernel");
    }
};

}  // namespace

std::shared_ptr<PlatformRuntime> CreatePlatformRuntime()
{
    return std::make_shared<CudaPlatformRuntime>();
}

}  // namespace UC::ScatterStore
