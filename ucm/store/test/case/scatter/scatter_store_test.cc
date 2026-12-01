#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <gtest/gtest.h>
#include <memory>
#include <numeric>
#include <string>
#include <vector>
#include "detail/random.h"
#include "detail/types_helper.h"
#include "memory_plan.h"
#include "platform_runtime.h"
#include "ucmstore_v1.h"

extern "C" UC::StoreV1* MakePosixStore();
extern "C" UC::StoreV1* MakeCacheStore();
extern "C" UC::StoreV1* MakeScatterStore();

namespace {

using UC::Detail::Dictionary;
using UC::ScatterStore::CalculateStageMemoryPlan;
using UC::ScatterStore::CreatePlatformRuntime;
using UC::ScatterStore::EventHandle;
using UC::ScatterStore::PlatformRuntime;
using UC::ScatterStore::StreamHandle;
using UC::Test::Detail::Random;
using UC::Test::Detail::TypesHelper;

std::filesystem::path MakeTestRoot(const std::string& tag)
{
    std::filesystem::path base = std::filesystem::current_path();
    const char* envDir = std::getenv("UCM_TEST_IO_DIR");
    if (envDir != nullptr && *envDir != '\0') { base = envDir; }
    auto dir = base / ("ucm_scatter_test_" + tag);
    std::filesystem::create_directories(dir);
    return dir;
}

TEST(UCScatterMemoryPlanTest, MatchesExpectedLayoutAndStagingBytes)
{
    const std::vector<size_t> sizes{33280, 4096, 0, 1024};
    const auto plan = CalculateStageMemoryPlan(sizes, 40960, 3, 2, 4);
    EXPECT_EQ(plan.tensorCount, 4U);
    EXPECT_EQ(plan.chunkCount, 4U);
    EXPECT_EQ(plan.loadStagingBytes, 3U * 4U * 40960U);
    EXPECT_EQ(plan.dumpStagingBytes, 2U * 4U * 40960U);
    EXPECT_EQ(plan.chunkLayoutBytes, 4U * 4U * sizeof(uint64_t));
    EXPECT_EQ(plan.loadAddressBytes, 3U * 4U * 4U * sizeof(uint64_t));
    EXPECT_EQ(plan.dumpAddressBytes, 2U * 4U * 4U * sizeof(uint64_t));
    EXPECT_EQ(plan.TotalBytes(), plan.PayloadBytes() + plan.MetadataBytes());
}

TEST(UCScatterStoreTest, RoundTripDumpAndLoadMultiWindowUnalignedAndNullColumns)
{
    auto platform = CreatePlatformRuntime();
    ASSERT_NE(platform, nullptr);
    if (platform->SetDevice(0).Failure()) {
        GTEST_SKIP() << "Device 0 is unavailable in this environment";
    }

    Random rd;
    const auto uniqueId = "scatter_rt_" + rd.RandomString(8);
    const auto rootDir = MakeTestRoot(uniqueId);
    struct DirCleanup {
        std::filesystem::path path;
        ~DirCleanup()
        {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    } cleanup{rootDir};

    const std::vector<size_t> tensorSizes{33280, 1008, 0, 144};
    const size_t shardSize = 36864;  // 9 * 4096 >= 34432
    const size_t blockCount = 9;     // 2 full 4-block windows + 1 tail block

    std::unique_ptr<UC::StoreV1> posix(MakePosixStore());
    Dictionary posixCfg;
    posixCfg.Set("unique_id", uniqueId);
    posixCfg.SetNumber("device_id", static_cast<ssize_t>(0));
    posixCfg.SetNumber("tensor_size", shardSize);
    posixCfg.SetNumber("shard_size", shardSize);
    posixCfg.SetNumber("block_size", shardSize);
    posixCfg.Set("storage_backends", std::vector<std::string>{rootDir.string()});
    posixCfg.Set("posix_io_engine", std::string("aio"));
    posixCfg.Set("io_direct", true);
    ASSERT_EQ(posix->Setup(posixCfg), UC::Status::OK());

    std::unique_ptr<UC::StoreV1> cache(MakeCacheStore());
    Dictionary cacheCfg;
    cacheCfg.Set("store_backend", posix.get());
    cacheCfg.Set("unique_id", uniqueId);
    cacheCfg.SetNumber("device_id", static_cast<ssize_t>(0));
    cacheCfg.Set("tensor_size_list", std::vector<ssize_t>{static_cast<ssize_t>(shardSize)});
    cacheCfg.SetNumber("shard_size", shardSize);
    cacheCfg.SetNumber("block_size", shardSize);
    cacheCfg.Set("share_buffer_enable", true);
    cacheCfg.SetNumber("local_rank_size", static_cast<ssize_t>(1));
    cacheCfg.Set("cache_io_aggregation", false);
    cacheCfg.Set("cache_sdma_direct", false);
    cacheCfg.SetNumber("cache_buffer_capacity_gb", static_cast<ssize_t>(1));
    ASSERT_EQ(cache->Setup(cacheCfg), UC::Status::OK());

    std::unique_ptr<UC::StoreV1> scatter(MakeScatterStore());
    Dictionary scatterCfg;
    scatterCfg.Set("store_backend", cache.get());
    scatterCfg.Set("unique_id", uniqueId);
    scatterCfg.SetNumber("device_id", static_cast<ssize_t>(0));
    std::vector<ssize_t> tensorSizeSsize;
    for (const auto s : tensorSizes) { tensorSizeSsize.push_back(static_cast<ssize_t>(s)); }
    scatterCfg.Set("tensor_size_list", tensorSizeSsize);
    scatterCfg.SetNumber("shard_size", shardSize);
    scatterCfg.SetNumber("block_size", shardSize);
    scatterCfg.SetNumber("scatter_window_blocks", static_cast<ssize_t>(4));
    scatterCfg.SetNumber("scatter_load_slots", static_cast<ssize_t>(2));
    scatterCfg.SetNumber("scatter_dump_slots", static_cast<ssize_t>(2));
    scatterCfg.SetNumber("scatter_aiv_cores", static_cast<ssize_t>(2));
    scatterCfg.SetNumber("scatter_profile_sample_every", static_cast<ssize_t>(1));
    ASSERT_EQ(scatter->Setup(scatterCfg), UC::Status::OK());

    // Allocate device KV pages in scrambled order and leave column 2 (size 0) +
    // block 4 column 1 as nullptr to test null-address skipping.
    std::vector<UC::Detail::BlockId> blockIds;
    std::vector<std::vector<std::vector<uint8_t>>> expectedHost(blockCount);
    std::vector<std::vector<void*>> srcDevicePtrs(blockCount);
    std::vector<std::vector<void*>> dstDevicePtrs(blockCount);
    std::vector<void*> allDeviceAllocs;

    struct DeviceCleanup {
        std::shared_ptr<PlatformRuntime> runtime;
        std::vector<void*>* ptrs;
        ~DeviceCleanup()
        {
            for (void* p : *ptrs) { runtime->FreeDevice(p); }
        }
    } devCleanup{platform, &allDeviceAllocs};

    for (size_t b = 0; b < blockCount; ++b) {
        blockIds.push_back(TypesHelper::MakeBlockIdRandomly());
        expectedHost[b].resize(tensorSizes.size());
        srcDevicePtrs[b].assign(tensorSizes.size(), nullptr);
        dstDevicePtrs[b].assign(tensorSizes.size(), nullptr);
        for (size_t t = 0; t < tensorSizes.size(); ++t) {
            if (tensorSizes[t] == 0 || (b == 4 && t == 1)) { continue; }
            expectedHost[b][t].resize(tensorSizes[t]);
            for (size_t i = 0; i < tensorSizes[t]; ++i) {
                expectedHost[b][t][i] = static_cast<uint8_t>((b * 37 + t * 13 + i * 7 + 11) & 0xFF);
            }
            void* srcDev = nullptr;
            void* dstDev = nullptr;
            ASSERT_EQ(platform->AllocateDevice(&srcDev, tensorSizes[t], false), UC::Status::OK());
            allDeviceAllocs.push_back(srcDev);
            ASSERT_EQ(platform->AllocateDevice(&dstDev, tensorSizes[t], true), UC::Status::OK());
            allDeviceAllocs.push_back(dstDev);
            ASSERT_EQ(platform->CopyHostToDevice(srcDev, tensorSizes[t], expectedHost[b][t].data(),
                                                 tensorSizes[t], nullptr),
                      UC::Status::OK());
            srcDevicePtrs[b][t] = srcDev;
            dstDevicePtrs[b][t] = dstDev;
        }
    }

    StreamHandle computeStream = nullptr;
    EventHandle prereqEvent = nullptr;
    ASSERT_EQ(platform->CreateStream(&computeStream), UC::Status::OK());
    ASSERT_EQ(platform->CreateEvent(&prereqEvent, false), UC::Status::OK());
    ASSERT_EQ(platform->RecordEvent(prereqEvent, computeStream), UC::Status::OK());

    UC::Detail::TaskDesc dumpDesc;
    dumpDesc.prerequisiteHandle = reinterpret_cast<uintptr_t>(prereqEvent);
    for (size_t b = 0; b < blockCount; ++b) {
        dumpDesc.push_back({blockIds[b], 0, srcDevicePtrs[b]});
    }
    auto dumpTask = scatter->Dump(std::move(dumpDesc));
    ASSERT_TRUE(dumpTask.HasValue());
    ASSERT_EQ(scatter->Wait(dumpTask.Value()), UC::Status::OK());

    // Build cold-cache load instance against the same Posix directory to exercise
    // multi-window Posix -> Cache shard prefetch + Scatter load!
    std::unique_ptr<UC::StoreV1> cacheCold(MakeCacheStore());
    Dictionary cacheColdCfg = cacheCfg;
    cacheColdCfg.Set("unique_id", uniqueId + "_cold");
    ASSERT_EQ(cacheCold->Setup(cacheColdCfg), UC::Status::OK());

    std::unique_ptr<UC::StoreV1> scatterCold(MakeScatterStore());
    Dictionary scatterColdCfg = scatterCfg;
    scatterColdCfg.Set("store_backend", cacheCold.get());
    scatterColdCfg.Set("unique_id", uniqueId + "_cold");
    ASSERT_EQ(scatterCold->Setup(scatterColdCfg), UC::Status::OK());

    ASSERT_EQ(platform->RecordEvent(prereqEvent, computeStream), UC::Status::OK());
    UC::Detail::TaskDesc loadDesc;
    loadDesc.prerequisiteHandle = reinterpret_cast<uintptr_t>(prereqEvent);
    loadDesc.distributeBackendLoad = true;
    for (size_t b = 0; b < blockCount; ++b) {
        loadDesc.push_back({blockIds[b], 0, dstDevicePtrs[b]});
    }
    auto loadTask = scatterCold->Load(std::move(loadDesc));
    ASSERT_TRUE(loadTask.HasValue());
    ASSERT_EQ(scatterCold->Wait(loadTask.Value()), UC::Status::OK());

    platform->DestroyEvent(prereqEvent);
    platform->DestroyStream(computeStream);

    // Copy back from dstDevicePtrs via a fresh Dump into a verification Cache/Posix or aclrtMemcpy:
    // Use Dump from dstDevicePtrs into a verification store and compare Posix files, OR verify via
    // host buffer by dumping from dstDevicePtrs and reading Posix file!
    // Even simpler: Posix file at rootDir holds exact packed shard bytes, AND we can verify
    // dstDevicePtrs by dumping dstDevicePtrs to rootDir2 and comparing every tensor slice!
    const auto verifyDir = MakeTestRoot(uniqueId + "_verify");
    DirCleanup cleanupVerify{verifyDir};
    std::unique_ptr<UC::StoreV1> posixVerify(MakePosixStore());
    Dictionary posixVerifyCfg = posixCfg;
    posixVerifyCfg.Set("unique_id", uniqueId + "_verify");
    posixVerifyCfg.Set("storage_backends", std::vector<std::string>{verifyDir.string()});
    ASSERT_EQ(posixVerify->Setup(posixVerifyCfg), UC::Status::OK());

    std::unique_ptr<UC::StoreV1> cacheVerify(MakeCacheStore());
    Dictionary cacheVerifyCfg = cacheCfg;
    cacheVerifyCfg.Set("store_backend", posixVerify.get());
    cacheVerifyCfg.Set("unique_id", uniqueId + "_verify");
    ASSERT_EQ(cacheVerify->Setup(cacheVerifyCfg), UC::Status::OK());

    std::unique_ptr<UC::StoreV1> scatterVerify(MakeScatterStore());
    Dictionary scatterVerifyCfg = scatterCfg;
    scatterVerifyCfg.Set("store_backend", cacheVerify.get());
    scatterVerifyCfg.Set("unique_id", uniqueId + "_verify");
    ASSERT_EQ(scatterVerify->Setup(scatterVerifyCfg), UC::Status::OK());

    UC::Detail::TaskDesc reDumpDesc;
    for (size_t b = 0; b < blockCount; ++b) {
        reDumpDesc.push_back({blockIds[b], 0, dstDevicePtrs[b]});
    }
    auto reDumpTask = scatterVerify->Dump(std::move(reDumpDesc));
    ASSERT_TRUE(reDumpTask.HasValue());
    ASSERT_EQ(scatterVerify->Wait(reDumpTask.Value()), UC::Status::OK());

    // Read back DDR shards through CacheStore DDR load to verify every byte on CPU!
    for (size_t b = 0; b < blockCount; ++b) {
        std::vector<uint8_t> packed(shardSize, 0);
        UC::Detail::TaskDesc ddrLoad;
        ddrLoad.memoryType = UC::Detail::TaskDesc::MemoryType::DDR;
        ddrLoad.push_back({blockIds[b], 0, {packed.data()}});
        auto ddrTask = cacheVerify->Load(std::move(ddrLoad));
        ASSERT_TRUE(ddrTask.HasValue());
        ASSERT_EQ(cacheVerify->Wait(ddrTask.Value()), UC::Status::OK());

        size_t offset = 0;
        for (size_t t = 0; t < tensorSizes.size(); ++t) {
            if (!expectedHost[b][t].empty()) {
                EXPECT_EQ(std::memcmp(packed.data() + offset, expectedHost[b][t].data(),
                                      tensorSizes[t]),
                          0)
                    << "Mismatch at block=" << b << " tensor=" << t;
            }
            offset += tensorSizes[t];
        }
    }
}

}  // namespace
