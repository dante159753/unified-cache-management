#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "logger/logger.h"
#include "memory_plan.h"
#include "metrics_api.h"
#include "platform_runtime.h"
#include "scatter_runtime.h"
#include "ucmstore_v1.h"

namespace UC::ScatterStore {
namespace {

using Clock = std::chrono::steady_clock;

double Milliseconds(Clock::duration duration)
{
    return std::chrono::duration<double, std::milli>(duration).count();
}

struct DeviceBuffer {
    std::shared_ptr<PlatformRuntime> platform;
    void* data{nullptr};
    size_t size{0};

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : platform(std::move(other.platform)), data(other.data), size(other.size)
    {
        other.data = nullptr;
        other.size = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
    {
        if (this != &other) {
            Reset();
            platform = std::move(other.platform);
            data = other.data;
            size = other.size;
            other.data = nullptr;
            other.size = 0;
        }
        return *this;
    }
    ~DeviceBuffer() { Reset(); }

    Status Allocate(std::shared_ptr<PlatformRuntime> runtime, size_t bytes, bool zero = false)
    {
        Reset();
        platform = std::move(runtime);
        size = bytes;
        return platform->AllocateDevice(&data, bytes, zero);
    }

    void Reset()
    {
        if (data != nullptr && platform != nullptr) { platform->FreeDevice(data); }
        data = nullptr;
        size = 0;
        platform.reset();
    }
};

template <typename T>
struct HostBuffer {
    std::shared_ptr<PlatformRuntime> platform;
    T* data{nullptr};
    size_t count{0};

    HostBuffer() = default;
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;
    ~HostBuffer()
    {
        if (data != nullptr && platform != nullptr) { platform->FreeHost(data); }
    }

    Status Allocate(std::shared_ptr<PlatformRuntime> runtime, size_t elements)
    {
        platform = std::move(runtime);
        count = elements;
        void* raw = nullptr;
        auto status = platform->AllocateHost(&raw, elements * sizeof(T));
        if (status.Success()) { data = static_cast<T*>(raw); }
        return status;
    }
};

struct LoadSlot {
    std::shared_ptr<PlatformRuntime> platform;
    DeviceBuffer staging;
    DeviceBuffer kvAddresses;
    HostBuffer<uint64_t> hostAddresses;
    EventHandle sendFree{nullptr};
    bool inFlight{false};

    ~LoadSlot()
    {
        if (sendFree != nullptr && platform != nullptr) { platform->DestroyEvent(sendFree); }
    }
};

struct DumpSlot {
    std::shared_ptr<PlatformRuntime> platform;
    DeviceBuffer staging;
    DeviceBuffer kvAddresses;
    HostBuffer<uint64_t> hostAddresses;
    EventHandle ready{nullptr};

    ~DumpSlot()
    {
        if (ready != nullptr && platform != nullptr) { platform->DestroyEvent(ready); }
    }
};

struct PendingBackend {
    size_t window{};
    size_t slot{};
    size_t rows{};
    Detail::TaskHandle handle{};
    bool submitted{false};
    Status status{Status::OK()};
};

struct TimingWindow {
    PlatformRuntime* platform{nullptr};
    EventHandle start{nullptr};
    EventHandle scatterDone{nullptr};
    bool complete{false};

    TimingWindow() = default;
    TimingWindow(const TimingWindow&) = delete;
    TimingWindow& operator=(const TimingWindow&) = delete;
    TimingWindow(TimingWindow&& other) noexcept
        : platform(other.platform),
          start(other.start),
          scatterDone(other.scatterDone),
          complete(other.complete)
    {
        other.platform = nullptr;
        other.start = nullptr;
        other.scatterDone = nullptr;
        other.complete = false;
    }
    ~TimingWindow()
    {
        if (platform == nullptr) { return; }
        platform->DestroyEvent(start);
        platform->DestroyEvent(scatterDone);
    }

    bool Setup(PlatformRuntime& runtime)
    {
        platform = &runtime;
        return platform->CreateEvent(&start, true).Success() &&
               platform->CreateEvent(&scatterDone, true).Success();
    }

    bool Valid() const noexcept { return complete && start != nullptr && scatterDone != nullptr; }
};

struct LoadMetrics {
    double queueWaitMs{};
    double prefetchMs{};
    double slotWaitMs{};
    double backendSubmitMs{};
    double backendWaitMs{};
    double metadataMs{};
    double kernelSubmitMs{};
    double kernelDeviceMs{};
    double syncMs{};
    double totalMs{};
    size_t windows{};
};

struct DumpMetrics {
    double queueWaitMs{};
    double kernelSubmitMs{};
    double backendSubmitMs{};
    double backendWaitMs{};
    double syncMs{};
    double totalMs{};
    size_t windows{};
};

struct TaskState {
    enum class Operation { Load, Dump };
    explicit TaskState(Operation op, Detail::TaskDesc desc, bool profileSample)
        : operation(op), input(std::move(desc)), profile(profileSample), queuedAt(Clock::now())
    {
    }

    Operation operation;
    Detail::TaskDesc input;
    bool profile{false};
    Clock::time_point queuedAt;
    std::mutex mutex;
    std::condition_variable condition;
    bool done{false};
    Status status{Status::OK()};
};

class ScatterStoreImpl final : public StoreV1 {
public:
    ~ScatterStoreImpl() override
    {
        std::vector<std::shared_ptr<TaskState>> tasks;
        {
            std::lock_guard<std::mutex> lock(tasksMutex_);
            stopping_ = true;
            tasks.reserve(tasks_.size());
            for (const auto& item : tasks_) { tasks.push_back(item.second); }
        }
        for (const auto& task : tasks) {
            std::unique_lock<std::mutex> lock(task->mutex);
            task->condition.wait(lock, [&task] { return task->done; });
        }
        if (platform_ != nullptr && deviceId_ >= 0) { (void)platform_->SetDevice(deviceId_); }
        loadSlots_.clear();
        dumpSlots_.clear();
        chunkLayout_.Reset();
        runtime_.reset();
        platform_.reset();
    }

    Status Setup(const Detail::Dictionary& config) override
    {
        config.Get("store_backend", backend_);
        if (backend_ == nullptr) {
            return Status::InvalidParam("scatter store requires a backing store");
        }
        config.GetNumber("device_id", deviceId_);
        if (deviceId_ < 0) { return Status::OK(); }

        config.GetNumber("shard_size", shardSize_);
        config.GetNumber("block_size", blockSize_);
        size_t scalarTensorSize = 0;
        config.GetNumber("tensor_size", scalarTensorSize);
        config.GetNumbers("tensor_size_list", tensorSizes_);
        if (tensorSizes_.empty() && scalarTensorSize != 0 && shardSize_ != 0 &&
            shardSize_ % scalarTensorSize == 0) {
            tensorSizes_.assign(shardSize_ / scalarTensorSize, scalarTensorSize);
        }

        std::string uniqueId;
        config.Get("unique_id", uniqueId);
        config.Get("scatter_runtime_key", runtimeKey_);
        if (runtimeKey_.empty()) {
            runtimeKey_ = fmt::format("{}:device{}", uniqueId, deviceId_);
        }

        config.GetNumber("scatter_window_blocks", windowBlocks_);
        config.GetNumber("scatter_load_slots", loadSlotCount_);
        config.GetNumber("scatter_dump_slots", dumpSlotCount_);
        config.GetNumber("scatter_aiv_cores", scatterAivCores_);
        dumpAivCores_ = scatterAivCores_;
        config.GetNumber("scatter_dump_aiv_cores", dumpAivCores_);
        config.GetNumber("scatter_runtime_slot_streams", runtimeSlotStreamCount_);
        config.GetNumber("scatter_profile_sample_every", profileSampleEvery_);

        std::vector<ssize_t> cpuCores;
        config.Get("cpu_affinity_cores", cpuCores);

        if (blockSize_ == 0 || shardSize_ == 0 || blockSize_ % shardSize_ != 0) {
            return Status::InvalidParam("invalid scatter block_size({}) / shard_size({})",
                                        blockSize_, shardSize_);
        }
        if (scatterAivCores_ == 0 || scatterAivCores_ > kMaxCopyWorkers) {
            return Status::InvalidParam("scatter_aiv_cores({}) must be in [1, {}]",
                                        scatterAivCores_, kMaxCopyWorkers);
        }
        if (dumpAivCores_ == 0 || dumpAivCores_ > kMaxCopyWorkers) {
            return Status::InvalidParam("scatter_dump_aiv_cores({}) must be in [1, {}]",
                                        dumpAivCores_, kMaxCopyWorkers);
        }
        if (runtimeSlotStreamCount_ == 0) { runtimeSlotStreamCount_ = loadSlotCount_; }
        if (runtimeSlotStreamCount_ < loadSlotCount_) {
            return Status::InvalidParam(
                "scatter_runtime_slot_streams({}) must be >= scatter_load_slots({})",
                runtimeSlotStreamCount_, loadSlotCount_);
        }

        try {
            plan_ = CalculateStageMemoryPlan(tensorSizes_, shardSize_, loadSlotCount_,
                                             dumpSlotCount_, windowBlocks_);
        } catch (const std::exception& error) {
            return Status::InvalidParam(error.what());
        }

        auto runtimeResult = ScatterRuntime::Acquire(runtimeKey_, deviceId_,
                                                     runtimeSlotStreamCount_, cpuCores);
        if (!runtimeResult) { return runtimeResult.Error(); }
        runtime_ = std::move(runtimeResult).Value();
        platform_ = runtime_->Platform();

        auto status = platform_->SetDevice(deviceId_);
        if (status.Failure()) { return status; }

        status = SetupChunkLayout();
        if (status.Failure()) { return status; }
        status = SetupLoadSlots();
        if (status.Failure()) { return status; }
        status = SetupDumpSlots();
        if (status.Failure()) { return status; }

        UC_INFO(
            "ScatterStore setup: device={}, shard_size={}, tensors={}, chunks={}, "
            "window_blocks={}, load_slots={}, dump_slots={}, load_aiv={}, dump_aiv={}, "
            "hbm_bytes={}.",
            deviceId_, shardSize_, plan_.tensorCount, plan_.chunkCount, windowBlocks_,
            loadSlotCount_, dumpSlotCount_, scatterAivCores_, dumpAivCores_, plan_.TotalBytes());
        return Status::OK();
    }

    std::string Readme() const override { return "ScatterStore"; }

    Expected<std::vector<uint8_t>> Lookup(const Detail::BlockId* blocks, size_t num) override
    {
        return backend_->Lookup(blocks, num);
    }

    Expected<ssize_t> LookupOnPrefix(const Detail::BlockId* blocks, size_t num) override
    {
        return backend_->LookupOnPrefix(blocks, num);
    }

    Expected<ssize_t> LookupOnReverse(const Detail::BlockId* blocks, size_t num) override
    {
        return backend_->LookupOnReverse(blocks, num);
    }

    void Prefetch(const Detail::BlockId* blocks, size_t num) override
    {
        backend_->Prefetch(blocks, num);
    }

    void PrefetchShards(const Detail::Shard* shards, size_t num,
                        bool distributeBackendLoad) override
    {
        backend_->PrefetchShards(shards, num, distributeBackendLoad);
    }

    Status CheckHealth() override { return backend_->CheckHealth(); }

    Expected<Detail::TaskHandle> Load(Detail::TaskDesc input) override
    {
        if (deviceId_ < 0) { return Status::Error("scatter load is unavailable on scheduler"); }
        return Submit(TaskState::Operation::Load, std::move(input));
    }

    Expected<Detail::TaskHandle> Dump(Detail::TaskDesc input) override
    {
        if (deviceId_ < 0) { return Status::Error("scatter dump is unavailable on scheduler"); }
        return Submit(TaskState::Operation::Dump, std::move(input));
    }

    Expected<bool> Check(Detail::TaskHandle handle) override
    {
        if (deviceId_ < 0) { return Status::Error("scatter check is unavailable on scheduler"); }
        auto task = FindTask(handle);
        if (!task) { return Status::InvalidParam("invalid scatter task({})", handle); }
        std::lock_guard<std::mutex> lock(task->mutex);
        return bool{task->done};
    }

    Status Wait(Detail::TaskHandle handle) override
    {
        if (deviceId_ < 0) { return Status::Error("scatter wait is unavailable on scheduler"); }
        auto task = FindTask(handle);
        if (!task) { return Status::InvalidParam("invalid scatter task({})", handle); }
        std::unique_lock<std::mutex> lock(task->mutex);
        task->condition.wait(lock, [&task] { return task->done; });
        const auto status = task->status;
        lock.unlock();
        EraseTask(handle);
        return status;
    }

private:
    Status SetupChunkLayout()
    {
        std::vector<uint64_t> hostChunks;
        hostChunks.reserve(plan_.chunkCount * 4);
        size_t shardOffset = 0;
        for (size_t tensor = 0; tensor < tensorSizes_.size(); ++tensor) {
            const size_t tensorBytes = tensorSizes_[tensor];
            for (size_t offset = 0; offset < tensorBytes; offset += kCopyChunkBytes) {
                hostChunks.push_back(tensor);
                hostChunks.push_back(shardOffset + offset);
                hostChunks.push_back(offset);
                hostChunks.push_back(std::min(kCopyChunkBytes, tensorBytes - offset));
            }
            shardOffset += tensorBytes;
        }
        auto status = chunkLayout_.Allocate(platform_, plan_.chunkLayoutBytes, false);
        if (status.Failure()) { return status; }
        return platform_->CopyHostToDevice(chunkLayout_.data, chunkLayout_.size, hostChunks.data(),
                                           hostChunks.size() * sizeof(uint64_t), nullptr);
    }

    Status SetupLoadSlots()
    {
        const size_t windowPayloadBytes = windowBlocks_ * shardSize_;
        const size_t addressCount = windowBlocks_ * tensorSizes_.size();
        const size_t addressBytes = addressCount * sizeof(uint64_t);
        loadSlots_.reserve(loadSlotCount_);
        for (size_t i = 0; i < loadSlotCount_; ++i) {
            auto slot = std::make_unique<LoadSlot>();
            slot->platform = platform_;
            auto status = slot->staging.Allocate(platform_, windowPayloadBytes, false);
            if (status.Failure()) { return status; }
            status = slot->kvAddresses.Allocate(platform_, addressBytes, false);
            if (status.Failure()) { return status; }
            status = slot->hostAddresses.Allocate(platform_, addressCount);
            if (status.Failure()) { return status; }
            status = platform_->CreateEvent(&slot->sendFree, false);
            if (status.Failure()) { return status; }
            loadSlots_.push_back(std::move(slot));
        }
        return Status::OK();
    }

    Status SetupDumpSlots()
    {
        const size_t windowPayloadBytes = windowBlocks_ * shardSize_;
        const size_t addressCount = windowBlocks_ * tensorSizes_.size();
        const size_t addressBytes = addressCount * sizeof(uint64_t);
        dumpSlots_.reserve(dumpSlotCount_);
        for (size_t i = 0; i < dumpSlotCount_; ++i) {
            auto slot = std::make_unique<DumpSlot>();
            slot->platform = platform_;
            auto status = slot->staging.Allocate(platform_, windowPayloadBytes, true);
            if (status.Failure()) { return status; }
            status = slot->kvAddresses.Allocate(platform_, addressBytes, false);
            if (status.Failure()) { return status; }
            status = slot->hostAddresses.Allocate(platform_, addressCount);
            if (status.Failure()) { return status; }
            status = platform_->CreateEvent(&slot->ready, false);
            if (status.Failure()) { return status; }
            dumpSlots_.push_back(std::move(slot));
        }
        return Status::OK();
    }

    Expected<Detail::TaskHandle> Submit(TaskState::Operation op, Detail::TaskDesc input)
    {
        if (input.memoryType != Detail::TaskDesc::MemoryType::HBM) {
            return Status::InvalidParam("scatter store supports HBM tasks only");
        }
        for (const auto& shard : input) {
            if (shard.addrs.size() != tensorSizes_.size()) {
                return Status::InvalidParam("scatter shard address count({}) != tensor count({})",
                                            shard.addrs.size(), tensorSizes_.size());
            }
        }
        const uint64_t seq = taskSequence_.fetch_add(1, std::memory_order_relaxed) + 1;
        const bool profile = profileSampleEvery_ > 0 && (seq % profileSampleEvery_) == 0;
        auto task = std::make_shared<TaskState>(op, std::move(input), profile);
        const auto handle = nextHandle_.fetch_add(1, std::memory_order_relaxed);
        size_t retained = 0;
        {
            std::lock_guard<std::mutex> lock(tasksMutex_);
            if (stopping_) { return Status::Error("scatter store is stopping"); }
            tasks_.emplace(handle, task);
            retained = tasks_.size();
        }
        if (profile) {
            UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_task_queue_depth"),
                                     static_cast<double>(retained));
        }

        Status submitStatus = Status::OK();
        if (op == TaskState::Operation::Load) {
            submitStatus = runtime_->SubmitLoad(
                [this, task](PlatformRuntime& platform, StreamHandle) { ProcessLoad(task, platform); });
        } else {
            submitStatus = runtime_->SubmitDump(
                [this, task](PlatformRuntime& platform, StreamHandle stream) {
                    ProcessDump(task, platform, stream);
                });
        }
        if (submitStatus.Failure()) {
            Finish(task, submitStatus);
            EraseTask(handle);
            return submitStatus;
        }
        return Detail::TaskHandle{handle};
    }

    std::shared_ptr<TaskState> FindTask(Detail::TaskHandle handle)
    {
        std::lock_guard<std::mutex> lock(tasksMutex_);
        const auto found = tasks_.find(handle);
        return found == tasks_.end() ? nullptr : found->second;
    }

    void EraseTask(Detail::TaskHandle handle)
    {
        std::lock_guard<std::mutex> lock(tasksMutex_);
        tasks_.erase(handle);
    }

    static void Finish(const std::shared_ptr<TaskState>& task, Status status)
    {
        {
            std::lock_guard<std::mutex> lock(task->mutex);
            task->status = std::move(status);
            task->done = true;
        }
        task->condition.notify_all();
    }

    PendingBackend SubmitLoadWindow(const TaskState& task, size_t windowIndex, size_t slotIndex,
                                    LoadMetrics& metrics)
    {
        const size_t rowStart = windowIndex * windowBlocks_;
        const size_t rowCount = std::min(windowBlocks_, task.input.size() - rowStart);
        const size_t tensorCount = tensorSizes_.size();
        auto& slot = *loadSlots_[slotIndex];

        Detail::TaskDesc backendTask;
        backendTask.brief = "ScatterLoadWindow";
        backendTask.distributeBackendLoad = task.input.distributeBackendLoad;
        backendTask.reserve(rowCount);
        for (size_t row = 0; row < rowCount; ++row) {
            const auto& srcShard = task.input[rowStart + row];
            for (size_t t = 0; t < tensorCount; ++t) {
                slot.hostAddresses.data[row * tensorCount + t] =
                    reinterpret_cast<uint64_t>(srcShard.addrs[t]);
            }
            Detail::Shard stagedShard;
            stagedShard.owner = srcShard.owner;
            stagedShard.index = srcShard.index;
            stagedShard.addrs = {static_cast<uint8_t*>(slot.staging.data) + row * shardSize_};
            backendTask.push_back(std::move(stagedShard));
        }

        PendingBackend pending{windowIndex, slotIndex, rowCount, 0, false, Status::OK()};
        const auto started = Clock::now();
        auto result = backend_->Load(std::move(backendTask));
        metrics.backendSubmitMs += Milliseconds(Clock::now() - started);
        if (!result) {
            pending.status = result.Error();
            return pending;
        }
        pending.handle = result.Value();
        pending.submitted = true;
        return pending;
    }

    void ProcessLoad(const std::shared_ptr<TaskState>& task, PlatformRuntime& platform)
    {
        const auto taskStarted = Clock::now();
        const size_t totalRows = task->input.size();
        if (totalRows == 0) {
            Finish(task, Status::OK());
            return;
        }

        const size_t slotCount = loadSlots_.size();
        const size_t numWindows = (totalRows + windowBlocks_ - 1) / windowBlocks_;
        const size_t tensorCount = tensorSizes_.size();
        LoadMetrics metrics;
        metrics.queueWaitMs = Milliseconds(taskStarted - task->queuedAt);
        metrics.windows = numWindows;

        if (totalRows > windowBlocks_) {
            const auto prefetchStarted = Clock::now();
            std::vector<Detail::Shard> tailShards;
            tailShards.reserve(totalRows - windowBlocks_);
            for (size_t i = windowBlocks_; i < totalRows; ++i) {
                tailShards.push_back({task->input[i].owner, task->input[i].index, {}});
            }
            backend_->PrefetchShards(tailShards.data(), tailShards.size(),
                                     task->input.distributeBackendLoad);
            metrics.prefetchMs = Milliseconds(Clock::now() - prefetchStarted);
        }

        Status firstError = Status::OK();
        std::vector<PendingBackend> pending(slotCount);
        std::vector<bool> hasPending(slotCount, false);
        std::vector<bool> taskSlots(slotCount, false);
        std::vector<bool> prereqWaited(slotCount, false);
        std::vector<TimingWindow> timingWindows;
        if (task->profile) { timingWindows.reserve(numWindows); }

        auto reclaim = [&](size_t slotIndex) -> Status {
            auto& slot = *loadSlots_[slotIndex];
            if (!slot.inFlight) { return Status::OK(); }
            const auto started = Clock::now();
            auto status = platform.SynchronizeEvent(slot.sendFree);
            metrics.slotWaitMs += Milliseconds(Clock::now() - started);
            if (status.Success()) { slot.inFlight = false; }
            return status;
        };

        auto submit = [&](size_t windowIndex, size_t slotIndex) {
            pending[slotIndex] = SubmitLoadWindow(*task, windowIndex, slotIndex, metrics);
            hasPending[slotIndex] = true;
        };

        const size_t firstSlot = nextLoadSlot_;
        nextLoadSlot_ = (nextLoadSlot_ + numWindows) % slotCount;
        size_t nextWindowToSubmit = 0;

        while (nextWindowToSubmit < numWindows && nextWindowToSubmit < slotCount) {
            const size_t slotIndex = (firstSlot + nextWindowToSubmit) % slotCount;
            auto status = reclaim(slotIndex);
            if (status.Failure()) {
                firstError = status;
                break;
            }
            submit(nextWindowToSubmit, slotIndex);
            ++nextWindowToSubmit;
        }

        for (size_t windowIndex = 0; windowIndex < numWindows && firstError.Success();
             ++windowIndex) {
            const size_t slotIndex = (firstSlot + windowIndex) % slotCount;
            if (!hasPending[slotIndex]) {
                auto status = reclaim(slotIndex);
                if (status.Failure()) {
                    firstError = status;
                    break;
                }
                submit(windowIndex, slotIndex);
                nextWindowToSubmit = std::max(nextWindowToSubmit, windowIndex + 1);
            }

            auto current = std::move(pending[slotIndex]);
            hasPending[slotIndex] = false;
            if (current.status.Success() && current.submitted) {
                const auto waitStarted = Clock::now();
                current.status = backend_->Wait(current.handle);
                metrics.backendWaitMs += Milliseconds(Clock::now() - waitStarted);
            }

            if (current.status.Success() && nextWindowToSubmit < numWindows) {
                const size_t nextSlot = (firstSlot + nextWindowToSubmit) % slotCount;
                if (nextSlot != slotIndex && !hasPending[nextSlot]) {
                    auto reclaimStatus = reclaim(nextSlot);
                    if (reclaimStatus.Success()) {
                        submit(nextWindowToSubmit, nextSlot);
                        ++nextWindowToSubmit;
                    } else if (firstError.Success()) {
                        firstError = reclaimStatus;
                    }
                }
            }

            if (current.status.Failure()) {
                if (firstError.Success()) { firstError = current.status; }
                break;
            }

            auto& slot = *loadSlots_[slotIndex];
            const auto stream = runtime_->SlotStream(slotIndex);
            const auto metaStarted = Clock::now();
            auto status = platform.CopyHostToDevice(
                slot.kvAddresses.data, slot.kvAddresses.size, slot.hostAddresses.data,
                current.rows * tensorCount * sizeof(uint64_t), stream);
            metrics.metadataMs += Milliseconds(Clock::now() - metaStarted);
            if (status.Failure()) {
                firstError = status;
                break;
            }

            if (task->input.prerequisiteHandle != 0 && !prereqWaited[slotIndex]) {
                status = platform.WaitEvent(
                    stream, reinterpret_cast<EventHandle>(task->input.prerequisiteHandle));
                if (status.Failure()) {
                    firstError = status;
                    break;
                }
                prereqWaited[slotIndex] = true;
            }

            TimingWindow* timing = nullptr;
            if (task->profile) {
                timingWindows.emplace_back();
                if (timingWindows.back().Setup(platform) &&
                    platform.RecordEvent(timingWindows.back().start, stream).Success()) {
                    timing = &timingWindows.back();
                }
            }

            const size_t taskCount = current.rows * plan_.chunkCount;
            const auto usedWorkers = static_cast<uint32_t>(std::min(scatterAivCores_, taskCount));
            const auto launchStarted = Clock::now();
            status = platform.LaunchCompactCopy(
                stream, slot.staging.data, slot.kvAddresses.data, chunkLayout_.data,
                static_cast<uint32_t>(current.rows), static_cast<uint32_t>(plan_.chunkCount),
                static_cast<uint32_t>(tensorCount), shardSize_, usedWorkers, true);
            metrics.kernelSubmitMs += Milliseconds(Clock::now() - launchStarted);
            if (status.Failure()) {
                firstError = status;
                break;
            }

            if (timing != nullptr &&
                platform.RecordEvent(timing->scatterDone, stream).Success()) {
                timing->complete = true;
            }

            status = platform.RecordEvent(slot.sendFree, stream);
            if (status.Failure()) {
                firstError = status;
                break;
            }
            slot.inFlight = true;
            taskSlots[slotIndex] = true;
        }

        for (size_t slotIndex = 0; slotIndex < slotCount; ++slotIndex) {
            if (!hasPending[slotIndex]) { continue; }
            auto& leftover = pending[slotIndex];
            if (leftover.submitted) {
                const auto waitStarted = Clock::now();
                auto waitStatus = backend_->Wait(leftover.handle);
                metrics.backendWaitMs += Milliseconds(Clock::now() - waitStarted);
                if (waitStatus.Failure() && firstError.Success()) { firstError = waitStatus; }
            }
            hasPending[slotIndex] = false;
        }

        const auto completionStream = runtime_->CompletionStream();
        for (size_t slotIndex = 0; slotIndex < slotCount; ++slotIndex) {
            if (!taskSlots[slotIndex]) { continue; }
            auto status = platform.WaitEvent(completionStream, loadSlots_[slotIndex]->sendFree);
            if (status.Failure() && firstError.Success()) { firstError = status; }
        }
        const auto syncStarted = Clock::now();
        auto syncStatus = platform.SynchronizeStream(completionStream);
        metrics.syncMs = Milliseconds(Clock::now() - syncStarted);
        if (syncStatus.Failure() && firstError.Success()) { firstError = syncStatus; }

        if (task->profile && syncStatus.Success()) {
            for (auto& timing : timingWindows) {
                if (!timing.Valid()) { continue; }
                float elapsed = 0.0F;
                if (platform.EventElapsedTime(&elapsed, timing.start, timing.scatterDone)
                        .Success()) {
                    metrics.kernelDeviceMs += elapsed;
                }
            }
        }
        metrics.totalMs = Milliseconds(Clock::now() - taskStarted);
        RecordLoadMetrics(metrics, task->profile);
        Finish(task, firstError);
    }

    PendingBackend SubmitDumpWindow(const TaskState& task, size_t windowIndex, size_t slotIndex,
                                    PlatformRuntime& platform, StreamHandle stream,
                                    DumpMetrics& metrics)
    {
        const size_t rowStart = windowIndex * windowBlocks_;
        const size_t rowCount = std::min(windowBlocks_, task.input.size() - rowStart);
        const size_t tensorCount = tensorSizes_.size();
        auto& slot = *dumpSlots_[slotIndex];

        Detail::TaskDesc backendTask;
        backendTask.brief = "ScatterDumpWindow";
        backendTask.reserve(rowCount);
        bool hasPayload = false;
        for (size_t row = 0; row < rowCount; ++row) {
            const auto& srcShard = task.input[rowStart + row];
            for (size_t t = 0; t < tensorCount; ++t) {
                const auto addr = reinterpret_cast<uint64_t>(srcShard.addrs[t]);
                slot.hostAddresses.data[row * tensorCount + t] = addr;
                if (addr != 0 && tensorSizes_[t] != 0) { hasPayload = true; }
            }
            Detail::Shard stagedShard;
            stagedShard.owner = srcShard.owner;
            stagedShard.index = srcShard.index;
            stagedShard.addrs = {static_cast<uint8_t*>(slot.staging.data) + row * shardSize_};
            backendTask.push_back(std::move(stagedShard));
        }

        PendingBackend pending{windowIndex, slotIndex, rowCount, 0, false, Status::OK()};
        if (hasPayload) {
            const auto launchStarted = Clock::now();
            auto status = platform.CopyHostToDevice(
                slot.kvAddresses.data, slot.kvAddresses.size, slot.hostAddresses.data,
                rowCount * tensorCount * sizeof(uint64_t), stream);
            if (status.Failure()) {
                pending.status = status;
                return pending;
            }
            const size_t taskCount = rowCount * plan_.chunkCount;
            const auto usedWorkers = static_cast<uint32_t>(std::min(dumpAivCores_, taskCount));
            status = platform.LaunchCompactCopy(
                stream, slot.staging.data, slot.kvAddresses.data, chunkLayout_.data,
                static_cast<uint32_t>(rowCount), static_cast<uint32_t>(plan_.chunkCount),
                static_cast<uint32_t>(tensorCount), shardSize_, usedWorkers, false);
            metrics.kernelSubmitMs += Milliseconds(Clock::now() - launchStarted);
            if (status.Failure()) {
                pending.status = status;
                return pending;
            }
        }

        auto status = platform.RecordEvent(slot.ready, stream);
        if (status.Failure()) {
            pending.status = status;
            return pending;
        }
        backendTask.prerequisiteHandle = reinterpret_cast<uintptr_t>(slot.ready);
        const auto submitStarted = Clock::now();
        auto result = backend_->Dump(std::move(backendTask));
        metrics.backendSubmitMs += Milliseconds(Clock::now() - submitStarted);
        if (!result) {
            pending.status = result.Error();
            return pending;
        }
        pending.handle = result.Value();
        pending.submitted = true;
        return pending;
    }

    void ProcessDump(const std::shared_ptr<TaskState>& task, PlatformRuntime& platform,
                     StreamHandle stream)
    {
        const auto taskStarted = Clock::now();
        const size_t totalRows = task->input.size();
        if (totalRows == 0) {
            Finish(task, Status::OK());
            return;
        }

        const size_t numWindows = (totalRows + windowBlocks_ - 1) / windowBlocks_;
        DumpMetrics metrics;
        metrics.queueWaitMs = Milliseconds(taskStarted - task->queuedAt);
        metrics.windows = numWindows;

        Status firstError = Status::OK();
        if (task->input.prerequisiteHandle != 0) {
            firstError = platform.WaitEvent(
                stream, reinterpret_cast<EventHandle>(task->input.prerequisiteHandle));
        }

        std::deque<size_t> freeSlots;
        for (size_t i = 0; i < dumpSlots_.size(); ++i) { freeSlots.push_back(i); }
        std::deque<PendingBackend> active;
        size_t nextWindow = 0;

        auto submitReadyWindows = [&] {
            while (firstError.Success() && nextWindow < numWindows && !freeSlots.empty()) {
                const size_t slotIndex = freeSlots.front();
                freeSlots.pop_front();
                auto pending = SubmitDumpWindow(*task, nextWindow, slotIndex, platform, stream,
                                                metrics);
                ++nextWindow;
                if (pending.status.Failure()) {
                    firstError = pending.status;
                    freeSlots.push_back(slotIndex);
                    break;
                }
                active.push_back(std::move(pending));
            }
        };

        submitReadyWindows();
        while (!active.empty()) {
            auto current = std::move(active.front());
            active.pop_front();
            if (current.submitted) {
                const auto waitStarted = Clock::now();
                auto waitStatus = backend_->Wait(current.handle);
                metrics.backendWaitMs += Milliseconds(Clock::now() - waitStarted);
                if (waitStatus.Failure() && firstError.Success()) { firstError = waitStatus; }
            }
            freeSlots.push_back(current.slot);
            submitReadyWindows();
        }

        const auto syncStarted = Clock::now();
        auto syncStatus = platform.SynchronizeStream(stream);
        metrics.syncMs = Milliseconds(Clock::now() - syncStarted);
        if (syncStatus.Failure() && firstError.Success()) { firstError = syncStatus; }

        metrics.totalMs = Milliseconds(Clock::now() - taskStarted);
        RecordDumpMetrics(metrics, task->profile);
        Finish(task, firstError);
    }

    static void RecordLoadMetrics(const LoadMetrics& metrics, bool profiled)
    {
        if (!profiled) { return; }
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_task_queue_wait_ms"),
                                 metrics.queueWaitMs);
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_load_windows"),
                                 static_cast<double>(metrics.windows));
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_load_prefetch_ms"), metrics.prefetchMs);
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_load_slot_reclaim_wait_ms"),
                                 metrics.slotWaitMs);
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_load_backend_submit_ms"),
                                 metrics.backendSubmitMs);
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_load_backend_wait_ms"),
                                 metrics.backendWaitMs);
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_load_metadata_ms"), metrics.metadataMs);
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_load_kernel_submit_ms"),
                                 metrics.kernelSubmitMs);
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_load_kernel_device_ms"),
                                 metrics.kernelDeviceMs);
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_load_sync_ms"), metrics.syncMs);
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_load_total_ms"), metrics.totalMs);
    }

    static void RecordDumpMetrics(const DumpMetrics& metrics, bool profiled)
    {
        if (!profiled) { return; }
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_task_queue_wait_ms"),
                                 metrics.queueWaitMs);
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_dump_windows"),
                                 static_cast<double>(metrics.windows));
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_dump_kernel_submit_ms"),
                                 metrics.kernelSubmitMs);
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_dump_backend_submit_ms"),
                                 metrics.backendSubmitMs);
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_dump_backend_wait_ms"),
                                 metrics.backendWaitMs);
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_dump_sync_ms"), metrics.syncMs);
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("scatter_dump_total_ms"), metrics.totalMs);
    }

    StoreV1* backend_{nullptr};
    int32_t deviceId_{-1};
    size_t shardSize_{0};
    size_t blockSize_{0};
    std::vector<size_t> tensorSizes_;
    size_t windowBlocks_{kDefaultWindowBlocks};
    size_t loadSlotCount_{kDefaultLoadSlots};
    size_t dumpSlotCount_{kDefaultDumpSlots};
    size_t scatterAivCores_{kDefaultAivCores};
    size_t dumpAivCores_{kDefaultAivCores};
    size_t runtimeSlotStreamCount_{0};
    size_t profileSampleEvery_{0};
    size_t nextLoadSlot_{0};
    std::string runtimeKey_;
    StageMemoryPlan plan_{};
    std::shared_ptr<ScatterRuntime> runtime_;
    std::shared_ptr<PlatformRuntime> platform_;
    DeviceBuffer chunkLayout_;
    std::vector<std::unique_ptr<LoadSlot>> loadSlots_;
    std::vector<std::unique_ptr<DumpSlot>> dumpSlots_;
    std::atomic<Detail::TaskHandle> nextHandle_{1};
    std::atomic<uint64_t> taskSequence_{0};
    std::mutex tasksMutex_;
    std::unordered_map<Detail::TaskHandle, std::shared_ptr<TaskState>> tasks_;
    bool stopping_{false};
};

}  // namespace

}  // namespace UC::ScatterStore

extern "C" UC::StoreV1* MakeScatterStore()
{
    return new UC::ScatterStore::ScatterStoreImpl();
}
