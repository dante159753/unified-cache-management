#include "scatter_runtime.h"
#include <unordered_map>
#include <utility>
#include "logger/logger.h"
#include "thread/cpu_affinity.h"

namespace UC::ScatterStore {
namespace {

std::mutex gRegistryMutex;
std::unordered_map<std::string, std::weak_ptr<ScatterRuntime>> gRegistry;

}  // namespace

ScatterRuntime::ScatterRuntime(std::string key, int32_t deviceId)
    : key_(std::move(key)), deviceId_(deviceId)
{
}

Expected<std::shared_ptr<ScatterRuntime>> ScatterRuntime::Acquire(
    const std::string& key, int32_t deviceId, size_t slotStreamCount,
    const std::vector<ssize_t>& cpuCores)
{
    std::lock_guard<std::mutex> lock(gRegistryMutex);
    const auto found = gRegistry.find(key);
    if (found != gRegistry.end()) {
        if (auto runtime = found->second.lock()) {
            if (runtime->deviceId_ != deviceId) {
                return Status::InvalidParam("scatter runtime device mismatch({}/{})",
                                            runtime->deviceId_, deviceId);
            }
            if (runtime->slotStreams_.size() < slotStreamCount) {
                return Status::InvalidParam(
                    "scatter runtime has fewer slot streams than requested({}/{})",
                    slotStreamCount, runtime->slotStreams_.size());
            }
            return std::move(runtime);
        }
    }
    auto runtime = std::shared_ptr<ScatterRuntime>(new ScatterRuntime(key, deviceId));
    auto status = runtime->Setup(slotStreamCount, cpuCores);
    if (status.Failure()) { return status; }
    gRegistry[key] = runtime;
    return std::move(runtime);
}

Status ScatterRuntime::Setup(size_t slotStreamCount, const std::vector<ssize_t>& cpuCores)
{
    if (slotStreamCount == 0) {
        return Status::InvalidParam("scatter slot stream count must be positive");
    }
    cpuCores_ = cpuCores;
    platform_ = CreatePlatformRuntime();
    if (platform_ == nullptr) { return Status::Error("scatter platform runtime unavailable"); }
    auto status = platform_->SetDevice(deviceId_);
    if (status.Failure()) { return status; }
    status = platform_->CreateStream(&completionStream_);
    if (status.Failure()) { return status; }
    status = platform_->CreateStream(&dumpStream_);
    if (status.Failure()) { return status; }
    slotStreams_.reserve(slotStreamCount);
    for (size_t i = 0; i < slotStreamCount; ++i) {
        StreamHandle stream = nullptr;
        status = platform_->CreateStream(&stream);
        if (status.Failure()) { return status; }
        slotStreams_.push_back(stream);
    }
    loadThread_ = std::thread(&ScatterRuntime::Loop, this, false);
    dumpThread_ = std::thread(&ScatterRuntime::Loop, this, true);
    return Status::OK();
}

ScatterRuntime::~ScatterRuntime()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    condition_.notify_all();
    if (loadThread_.joinable()) { loadThread_.join(); }
    if (dumpThread_.joinable()) { dumpThread_.join(); }
    if (platform_ == nullptr) { return; }
    (void)platform_->SetDevice(deviceId_);
    for (const auto stream : slotStreams_) { platform_->DestroyStream(stream); }
    slotStreams_.clear();
    for (auto* stream : {&completionStream_, &dumpStream_}) {
        if (*stream != nullptr) {
            platform_->DestroyStream(*stream);
            *stream = nullptr;
        }
    }
}

Status ScatterRuntime::SubmitLoad(Work work) { return Submit(std::move(work), false); }

Status ScatterRuntime::SubmitDump(Work work) { return Submit(std::move(work), true); }

StreamHandle ScatterRuntime::SlotStream(size_t index) const
{
    return slotStreams_[index % slotStreams_.size()];
}

Status ScatterRuntime::Submit(Work work, bool dump)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) { return Status::Error("scatter runtime is stopping"); }
        (dump ? dumpQueue_ : loadQueue_).push_back(std::move(work));
    }
    condition_.notify_all();
    return Status::OK();
}

void ScatterRuntime::Loop(bool dump)
{
    auto nameStatus = CpuAffinity::SetCurrentThreadName(dump ? "ucm_scat_dump" : "ucm_scat_rt");
    if (nameStatus.Failure()) {
        UC_WARN("Failed({}) to set scatter runtime thread name.", nameStatus);
    }
    if (!cpuCores_.empty()) {
        auto affStatus = CpuAffinity::SetCpuAffinity4CurrentThread(cpuCores_);
        if (affStatus.Failure()) {
            UC_WARN("Failed({}) to set scatter runtime thread affinity.", affStatus);
        }
    }
    (void)platform_->SetDevice(deviceId_);
    auto& queue = dump ? dumpQueue_ : loadQueue_;
    const auto stream = dump ? dumpStream_ : completionStream_;
    for (;;) {
        Work work;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            condition_.wait(lock, [this, &queue] { return stopping_ || !queue.empty(); });
            if (stopping_ && queue.empty()) { return; }
            work = std::move(queue.front());
            queue.pop_front();
        }
        work(*platform_, stream);
    }
}

}  // namespace UC::ScatterStore
