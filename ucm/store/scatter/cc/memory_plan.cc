#include "memory_plan.h"
#include <numeric>
#include <stdexcept>

namespace UC::ScatterStore {

StageMemoryPlan CalculateStageMemoryPlan(const std::vector<size_t>& tensorSizes, size_t shardSize,
                                         size_t loadSlots, size_t dumpSlots, size_t windowBlocks)
{
    if (tensorSizes.empty() || shardSize == 0 || loadSlots == 0 || dumpSlots == 0 ||
        windowBlocks == 0) {
        throw std::invalid_argument("invalid scatter memory plan parameter");
    }
    size_t logicalSize = 0;
    size_t chunkCount = 0;
    for (const auto size : tensorSizes) {
        if (size > shardSize - logicalSize) {
            throw std::invalid_argument("scatter tensor sizes exceed shard size");
        }
        logicalSize += size;
        chunkCount += (size + kCopyChunkBytes - 1) / kCopyChunkBytes;
    }
    if (logicalSize == 0 || chunkCount == 0) {
        throw std::invalid_argument("scatter tensor sizes must contain non-empty payload");
    }

    const size_t windowPayloadBytes = windowBlocks * shardSize;
    const size_t windowAddressBytes = windowBlocks * tensorSizes.size() * sizeof(uint64_t);

    StageMemoryPlan plan;
    plan.shardSize = shardSize;
    plan.tensorCount = tensorSizes.size();
    plan.chunkCount = chunkCount;
    plan.windowBlocks = windowBlocks;
    plan.loadSlots = loadSlots;
    plan.dumpSlots = dumpSlots;
    plan.loadStagingBytes = loadSlots * windowPayloadBytes;
    plan.dumpStagingBytes = dumpSlots * windowPayloadBytes;
    plan.chunkLayoutBytes = chunkCount * 4 * sizeof(uint64_t);
    plan.loadAddressBytes = loadSlots * windowAddressBytes;
    plan.dumpAddressBytes = dumpSlots * windowAddressBytes;
    return plan;
}

}  // namespace UC::ScatterStore
