#ifndef UNIFIEDCACHE_SCATTER_MEMORY_PLAN_H
#define UNIFIEDCACHE_SCATTER_MEMORY_PLAN_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace UC::ScatterStore {

constexpr size_t kDefaultWindowBlocks = 4;
constexpr size_t kCopyChunkBytes = 32 * 1024;
constexpr size_t kDefaultAivCores = 2;
constexpr size_t kMaxCopyWorkers = 40;
constexpr size_t kDefaultLoadSlots = 2;
constexpr size_t kDefaultDumpSlots = 2;

struct StageMemoryPlan {
    size_t shardSize{};
    size_t tensorCount{};
    size_t chunkCount{};
    size_t windowBlocks{};
    size_t loadSlots{};
    size_t dumpSlots{};
    size_t loadStagingBytes{};
    size_t dumpStagingBytes{};
    size_t chunkLayoutBytes{};
    size_t loadAddressBytes{};
    size_t dumpAddressBytes{};

    size_t PayloadBytes() const noexcept { return loadStagingBytes + dumpStagingBytes; }
    size_t MetadataBytes() const noexcept
    {
        return chunkLayoutBytes + loadAddressBytes + dumpAddressBytes;
    }
    size_t TotalBytes() const noexcept { return PayloadBytes() + MetadataBytes(); }
};

StageMemoryPlan CalculateStageMemoryPlan(const std::vector<size_t>& tensorSizes, size_t shardSize,
                                         size_t loadSlots = kDefaultLoadSlots,
                                         size_t dumpSlots = kDefaultDumpSlots,
                                         size_t windowBlocks = kDefaultWindowBlocks);

}  // namespace UC::ScatterStore

#endif
