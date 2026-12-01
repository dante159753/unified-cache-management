#ifndef UNIFIEDCACHE_SCATTER_RUNTIME_H
#define UNIFIEDCACHE_SCATTER_RUNTIME_H

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "platform_runtime.h"
#include "status/status.h"

namespace UC::ScatterStore {

class ScatterRuntime {
public:
    using Work = std::function<void(PlatformRuntime&, StreamHandle)>;

    static Expected<std::shared_ptr<ScatterRuntime>> Acquire(const std::string& key,
                                                             int32_t deviceId,
                                                             size_t slotStreamCount,
                                                             const std::vector<ssize_t>& cpuCores);

    ~ScatterRuntime();
    ScatterRuntime(const ScatterRuntime&) = delete;
    ScatterRuntime& operator=(const ScatterRuntime&) = delete;

    Status SubmitLoad(Work work);
    Status SubmitDump(Work work);

    const std::shared_ptr<PlatformRuntime>& Platform() const noexcept { return platform_; }
    StreamHandle SlotStream(size_t index) const;
    StreamHandle CompletionStream() const noexcept { return completionStream_; }
    StreamHandle DumpStream() const noexcept { return dumpStream_; }

private:
    ScatterRuntime(std::string key, int32_t deviceId);
    Status Setup(size_t slotStreamCount, const std::vector<ssize_t>& cpuCores);
    Status Submit(Work work, bool dump);
    void Loop(bool dump);

    std::string key_;
    int32_t deviceId_{-1};
    std::vector<ssize_t> cpuCores_;
    std::shared_ptr<PlatformRuntime> platform_;
    StreamHandle completionStream_{nullptr};
    StreamHandle dumpStream_{nullptr};
    std::vector<StreamHandle> slotStreams_;
    std::mutex mutex_;
    std::condition_variable condition_;
    std::deque<Work> loadQueue_;
    std::deque<Work> dumpQueue_;
    std::thread loadThread_;
    std::thread dumpThread_;
    bool stopping_{false};
};

}  // namespace UC::ScatterStore

#endif
