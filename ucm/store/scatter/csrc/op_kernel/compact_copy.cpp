#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr uint32_t kChunkFields = 4;
constexpr uint32_t kTileBytes = 32 * 1024;
constexpr uint32_t kBufferCount = 2;
constexpr uint32_t kDataBlockBytes = 32;

class CompactCopyKernel {
public:
    __aicore__ inline void Init(GM_ADDR stagingBuffer, GM_ADDR kvAddresses, GM_ADDR chunks,
                                uint32_t rowCount, uint32_t chunksPerBlock, uint32_t tensorCount,
                                uint64_t shardSize, uint32_t coreCount, uint32_t isScatter)
    {
        stagingBase_ = reinterpret_cast<uint64_t>(stagingBuffer);
        kvAddresses_ = reinterpret_cast<__gm__ uint64_t*>(kvAddresses);
        chunks_ = reinterpret_cast<__gm__ uint64_t*>(chunks);
        rowCount_ = rowCount;
        chunksPerBlock_ = chunksPerBlock;
        tensorCount_ = tensorCount;
        shardSize_ = shardSize;
        coreCount_ = coreCount;
        isScatter_ = isScatter != 0;
        pipe_.InitBuffer(copyQueue_, kBufferCount, kTileBytes);
    }

    __aicore__ inline void Process()
    {
        const uint32_t taskCount = rowCount_ * chunksPerBlock_;
        for (uint32_t task = GetBlockIdx(); task < taskCount; task += coreCount_) {
            const uint32_t row = task / chunksPerBlock_;
            const uint32_t chunk = task - row * chunksPerBlock_;
            const uint64_t chunkOffset = static_cast<uint64_t>(chunk) * kChunkFields;
            const uint32_t tensor = static_cast<uint32_t>(chunks_[chunkOffset]);
            const uint64_t kvAddress =
                kvAddresses_[static_cast<uint64_t>(row) * tensorCount_ + tensor];
            if (kvAddress == 0) { continue; }

            const uint64_t stagingAddress =
                stagingBase_ + static_cast<uint64_t>(row) * shardSize_ + chunks_[chunkOffset + 1];
            const uint64_t tensorAddress = kvAddress + chunks_[chunkOffset + 2];
            const uint64_t bytes = chunks_[chunkOffset + 3];
            if (isScatter_) {
                CopyTask(stagingAddress, tensorAddress, bytes);
            } else {
                CopyTask(tensorAddress, stagingAddress, bytes);
            }
        }
    }

private:
    __aicore__ inline void CopyTask(uint64_t source, uint64_t destination, uint64_t bytes)
    {
        for (uint64_t offset = 0; offset < bytes; offset += kTileBytes) {
            const uint32_t tile =
                static_cast<uint32_t>(bytes - offset < kTileBytes ? bytes - offset : kTileBytes);
            GlobalTensor<uint8_t> input;
            GlobalTensor<uint8_t> output;
            input.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(source + offset), tile);
            output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(destination + offset), tile);

            LocalTensor<uint8_t> local = copyQueue_.AllocTensor<uint8_t>();
            if (((source + offset) % kDataBlockBytes) == 0 &&
                ((destination + offset) % kDataBlockBytes) == 0 && (tile % kDataBlockBytes) == 0) {
                DataCopy(local, input, tile);
            } else {
                DataCopyExtParams params{1, tile, 0, 0, 0};
                DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
                DataCopyPad(local, input, params, padding);
            }
            copyQueue_.EnQue(local);
            local = copyQueue_.DeQue<uint8_t>();
            if (((source + offset) % kDataBlockBytes) == 0 &&
                ((destination + offset) % kDataBlockBytes) == 0 && (tile % kDataBlockBytes) == 0) {
                DataCopy(output, local, tile);
            } else {
                DataCopyExtParams params{1, tile, 0, 0, 0};
                DataCopyPad(output, local, params);
            }
            copyQueue_.FreeTensor(local);
        }
    }

    TPipe pipe_;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, kBufferCount> copyQueue_;
    __gm__ uint64_t* kvAddresses_;
    __gm__ uint64_t* chunks_;
    uint64_t stagingBase_;
    uint64_t shardSize_;
    uint32_t rowCount_;
    uint32_t chunksPerBlock_;
    uint32_t tensorCount_;
    uint32_t coreCount_;
    bool isScatter_;
};

}  // namespace

extern "C" __global__ __aicore__ void ucm_compact_copy_kernel(
    GM_ADDR stagingBuffer, GM_ADDR kvAddresses, GM_ADDR chunks, uint32_t rowCount,
    uint32_t chunksPerBlock, uint32_t tensorCount, uint64_t shardSize, uint32_t coreCount,
    uint32_t isScatter)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CompactCopyKernel kernel;
    kernel.Init(stagingBuffer, kvAddresses, chunks, rowCount, chunksPerBlock, tensorCount,
                shardSize, coreCount, isScatter);
    kernel.Process();
}

namespace ucm_compact_copy {

void Launch(void* stream, void* stagingBuffer, void* kvAddresses, void* chunks, uint32_t rowCount,
            uint32_t chunksPerBlock, uint32_t tensorCount, uint64_t shardSize, uint32_t usedCores,
            bool isScatter)
{
    ucm_compact_copy_kernel<<<usedCores, nullptr, stream>>>(
        static_cast<uint8_t*>(stagingBuffer), static_cast<uint64_t*>(kvAddresses),
        static_cast<uint64_t*>(chunks), rowCount, chunksPerBlock, tensorCount, shardSize, usedCores,
        isScatter ? 1U : 0U);
}

}  // namespace ucm_compact_copy
