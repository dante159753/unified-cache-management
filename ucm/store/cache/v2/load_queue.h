/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <future>
#include <memory>
#include <numeric>
#include <optional>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include "cache_buffer.h"
#include "copy_stream.h"
#include "ctrl_layout.h"
#include "global_config.h"
#include "logger/logger.h"
#include "metrics_api.h"
#include "status/status.h"
#include "template/spsc_ring_queue.h"
#include "thread/cpu_affinity.h"
#include "time/now_time.h"
#include "trans_task.h"
#include "ucmstore_v1.h"

namespace UC::Cache2 {

template <typename T, typename = void>
struct HasHostToDeviceBatchAsync : std::false_type {};

template <typename T>
struct HasHostToDeviceBatchAsync<
    T, std::void_t<decltype(std::declval<T&>().HostToDeviceBatchAsync(
           std::declval<const std::vector<void*>&>(), std::declval<const std::vector<void*>&>(),
           std::declval<const std::vector<size_t>&>()))>> : std::true_type {};

/**
 * @brief Load pipeline: host cache buffer (filled from backend) -> device.
 *
 * Two-stage design on SPSC queues (single producer: TransManager dispatch):
 *  - dispatcher_: pop task -> pin buffer slots (cache hits skip the backend)
 *    -> submit backend loads for cold owned slots -> push shard tasks in a
 *    rank-interleaved order -> prealloc follow-up shard slots.
 *  - transfer_: per shard, wait until the slot is ready (backend wait for
 *    owned slots, state polling for others). HBM then does an H2D scatter;
 *    only the last shard of that task carries the waiter and performs the
 *    single stream synchronize covering all pending H2D copies. DDR skips the
 *    device copy: Load memcpy's the whole shard, LoadOnToken splices the
 *    selected tensor ranges into the caller buffer.
 */
template <typename BufferT = Buffer, typename StreamT = CopyStream>
class LoadQ {
    using TaskPair = std::pair<TaskPtr, WaiterPtr>;
    using Handle = typename BufferT::Handle;
    using SlotState = CtrlLayout::SlotMeta::State;
    struct ShardTask {
        TaskPtr task;
        Detail::Shard* shard{nullptr};
        size_t filterIndex{0};
        std::optional<Handle> bufferHandle;
        Detail::TaskHandle backendTaskHandle{0};
        WaiterPtr waiter;
        bool fromCache{false};
        bool firstShard{false};
        // True for non-leader owned-miss shards in a batched backend_->Load()
        // call; the batch leader waits on backendTaskHandle first in FIFO order.
        bool batchedOwner{false};
        double enqueueTp{0};
    };

    alignas(64) std::atomic_bool stopDispatch_{false};
    alignas(64) std::atomic_bool stopTransfer_{false};
    TaskIdSet* failureSet_{nullptr};
    BufferT* buffer_{nullptr};
    StoreV1* backend_{nullptr};
    int32_t deviceId_{-1};
    size_t streamNumber_{1};
    bool sdmaDirect_{false};
    bool ioAggregation_{false};
    bool useGdr_{false};
    size_t localRankSize_{1};
    size_t nShardPerBlock_{0};
    size_t shardSize_{0};
    size_t timeoutMs_{0};
    size_t loadBackendBatchSize_{32};
    size_t loadH2dBatchSize_{32};
    std::vector<size_t> tensorSizes_{};
    std::vector<ssize_t> cpuAffinityCores_{};
    SpscRingQueue<TaskPair> waiting_{};
    SpscRingQueue<ShardTask> running_{};
    std::thread dispatcher_{};
    std::thread transfer_{};
    std::vector<ShardTask> holder_{};
    std::vector<void*> h2dBatchSrcs_{};
    std::vector<void*> h2dBatchDsts_{};
    std::vector<size_t> h2dBatchSizes_{};
    TaskPtr h2dBatchTask_{};
    size_t h2dBatchShards_{0};

public:
    LoadQ() = default;
    ~LoadQ() { Close(); }
    LoadQ(const LoadQ&) = delete;
    LoadQ& operator=(const LoadQ&) = delete;

    Status Setup(const Config& config, TaskIdSet* failureSet, BufferT* buffer)
    {
        failureSet_ = failureSet;
        buffer_ = buffer;
        backend_ = config.storeBackend;
        deviceId_ = config.deviceId;
        streamNumber_ = config.EffectiveStreamNumber();
        sdmaDirect_ = config.sdmaDirect;
        ioAggregation_ = config.ioAggregation;
        useGdr_ = config.useGdr;
        localRankSize_ = config.localRankSize;
        nShardPerBlock_ = config.blockSize / config.shardSize;
        shardSize_ = config.shardSize;
        timeoutMs_ = config.timeoutMs;
        // Clamp batch size well below exclusive buffer capacity so DispatchShards
        // can never stall waiting on buffer_->Get() while holding unpushed slots.
        const size_t safeBatchCap = std::max<size_t>(1, config.loadExclusiveBufferNumber / 4);
        loadBackendBatchSize_ = std::min(config.loadBackendBatchSize, safeBatchCap);
        loadH2dBatchSize_ = config.loadH2dBatchSize;
        tensorSizes_ = config.tensorSizes;
        cpuAffinityCores_ = config.cpuAffinityCores;
        waiting_.Setup(config.waitingQueueDepth);
        running_.Setup(config.runningQueueDepth);
        dispatcher_ = std::thread{&LoadQ::DispatchStage, this};
        std::promise<Status> started;
        auto fut = started.get_future();
        transfer_ = std::thread{&LoadQ::TransferStage, this, std::ref(started)};
        return fut.get();
    }
    void Submit(TaskPtr task, WaiterPtr waiter)
    {
        waiter->Up();
        if (waiting_.TryPush({task, waiter})) {
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_waiting_enqueue_total"), 1.0);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_waiting_bytes_total"),
                                 static_cast<double>(shardSize_ * task->desc.size()));
            return;
        }
        UC_ERROR("Waiting queue full, submit load task({}) failed.", task->id);
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_queue_full_total"), 1.0);
        RecordFailedShards(task->desc.size());
        failureSet_->Insert(task->id);
        waiter->Done();
    }
    void Close()
    {
        if (stopDispatch_.exchange(true)) { return; }
        if (dispatcher_.joinable()) { dispatcher_.join(); }
        DrainWaiting();
        stopTransfer_.store(true, std::memory_order_release);
        if (transfer_.joinable()) { transfer_.join(); }
        DrainRunning();
    }

private:
    void DispatchStage()
    {
        auto nameStatus = CpuAffinity::SetCurrentThreadName("ucm_load_disp");
        if (nameStatus.Failure()) {
            UC_WARN("Failed({}) to set load dispatch thread name.", nameStatus);
        }
        BindCpuAffinity();
        waiting_.ConsumerLoop(stopDispatch_, &LoadQ::DispatchOneTask, this);
    }
    void DispatchOneTask(TaskPair&& pair)
    {
        auto& [task, waiter] = pair;
        auto queueWaitMs = (NowTime::Now() - waiter->startTp) * 1e3;
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_queue_wait_duration_ms"), queueWaitMs);
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_waiting_dequeue_total"), 1.0);
        if (failureSet_->Contains(task->id)) {
            waiter->Done();
            return;
        }
        DispatchShards(task, waiter);
    }
    void DispatchShards(const TaskPtr& task, const WaiterPtr& waiter)
    {
        const auto startTp = NowTime::Now();
        const auto nShard = task->desc.size();
        if (task->type == Task::Type::LOAD_ON_TOKEN) {
            auto s = ValidateTokenFilter(task);
            if (s.Failure()) [[unlikely]] {
                UC_ERROR("LoadOnToken task({}) invalid filter: {}.", task->id, s);
                RecordFailedShards(nShard);
                task->Fail(s);
                FailTask(task, waiter);
                return;
            }
        }
        std::vector<size_t> indexes(nShard);
        if (task->desc.distributeBackendLoad) {
            indexes = RearrangeIndex(nShard, deviceId_, localRankSize_);
        } else {
            std::iota(indexes.begin(), indexes.end(), 0);
        }
        size_t backendSubmitCount = 0;
        size_t waitShardCount = 0;
        size_t pushedCount = 0;
        const size_t batchTarget = ComputeBackendBatchSize(nShard);
        constexpr size_t kNoLeader = static_cast<size_t>(-1);
        std::vector<ShardTask> pendingPush;
        Detail::TaskDesc pendingBackend;
        size_t batchLeaderIdx = kNoLeader;
        if (batchTarget > 1) {
            pendingPush.reserve(batchTarget * 2);
            pendingBackend.reserve(batchTarget);
        }

        auto failPending = [&]() {
            for (auto& pending : pendingPush) {
                if (pending.bufferHandle.has_value() && pending.bufferHandle->Owner() &&
                    pending.bufferHandle->GetState() != SlotState::Ready) {
                    pending.bufferHandle->MarkFailed();
                }
            }
            pendingPush.clear();
            pendingBackend.clear();
            batchLeaderIdx = kNoLeader;
        };

        auto flushPending = [&]() -> Status {
            if (pendingPush.empty()) { return Status::OK(); }
            if (!pendingBackend.empty()) {
                const size_t batchShards = pendingBackend.size();
                Detail::TaskDesc batchToSubmit;
                batchToSubmit.swap(pendingBackend);
                auto res = SubmitBackendLoadBatch(task, std::move(batchToSubmit));
                if (!res) [[unlikely]] {
                    failPending();
                    return res.Error();
                }
                pendingPush[batchLeaderIdx].backendTaskHandle = res.Value();
                backendSubmitCount += batchShards;
                batchLeaderIdx = kNoLeader;
            }
            const auto now = NowTime::Now();
            const size_t count = pendingPush.size();
            for (auto& pending : pendingPush) {
                pending.enqueueTp = now;
                running_.Push(std::move(pending));
            }
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_running_enqueue_total"),
                                 static_cast<double>(count));
            pushedCount += count;
            pendingPush.clear();
            return Status::OK();
        };

        for (size_t i = 0; i < nShard; ++i) {
            const auto originalIndex = indexes[i];
            auto& shard = task->desc[originalIndex];
            const auto remaining = RemainingTimeout(waiter);
            ShardTask shardTask;
            auto handleRes =
                task->desc.distributeBackendLoad
                    ? buffer_->Get(shard.owner, shard.index, true, originalIndex % localRankSize_,
                                   remaining)
                    : buffer_->Get(shard.owner, shard.index, true, kInvalid, remaining);
            if (!handleRes) [[unlikely]] {
                UC_ERROR(
                    "Failed({}) to acquire cache buffer slot for load task({}) shard({}, "
                    "offset={}).",
                    handleRes.Error(), task->id, originalIndex, shard.index);
                failPending();
                RecordLoadSourceShards(i, waitShardCount);
                RecordFailedShards(nShard - pushedCount);
                AbortDispatchedTask(task, waiter, pushedCount, handleRes.Error());
                return;
            }
            auto handle = std::move(handleRes).Value();
            shardTask.fromCache = handle.GetState() == SlotState::Ready;
            if (!shardTask.fromCache) { ++waitShardCount; }
            shardTask.task = task;
            shardTask.shard = &shard;
            if (task->type == Task::Type::LOAD_ON_TOKEN) { shardTask.filterIndex = originalIndex; }
            shardTask.waiter = (i + 1 < nShard) ? nullptr : waiter;
            shardTask.firstShard = i == 0;

            const bool needBackend = handle.Owner() && !shardTask.fromCache;
            if (needBackend) {
                if (!handle.HostAccessible()) {
                    UC_ERROR("Load task({}) shard miss on host-inaccessible slot.", task->id);
                    handle.MarkFailed();
                    failPending();
                    RecordLoadSourceShards(i + 1, waitShardCount);
                    RecordFailedShards(nShard - pushedCount);
                    AbortDispatchedTask(task, waiter, pushedCount,
                                        Status::Error("load on host-inaccessible slot"));
                    return;
                }
                if (backend_ == nullptr) {
                    UC_ERROR("Load task({}) shard miss without backend.", task->id);
                    handle.MarkFailed();
                    failPending();
                    RecordLoadSourceShards(i + 1, waitShardCount);
                    RecordFailedShards(nShard - pushedCount);
                    AbortDispatchedTask(task, waiter, pushedCount,
                                        Status::Error("load without backend"));
                    return;
                }
                if (batchTarget <= 1) {
                    Detail::TaskDesc singleTask;
                    singleTask.push_back(Detail::Shard{shard.owner, shard.index, {handle.Data()}});
                    auto res = SubmitBackendLoadBatch(task, std::move(singleTask));
                    if (!res) [[unlikely]] {
                        handle.MarkFailed();
                        RecordLoadSourceShards(i + 1, waitShardCount);
                        RecordFailedShards(nShard - pushedCount);
                        AbortDispatchedTask(task, waiter, pushedCount, res.Error());
                        return;
                    }
                    shardTask.backendTaskHandle = res.Value();
                    shardTask.bufferHandle = std::move(handle);
                    shardTask.enqueueTp = NowTime::Now();
                    running_.Push(std::move(shardTask));
                    Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_running_enqueue_total"),
                                         1.0);
                    ++backendSubmitCount;
                    ++pushedCount;
                    continue;
                }
                if (pendingBackend.empty()) {
                    batchLeaderIdx = pendingPush.size();
                } else {
                    shardTask.batchedOwner = true;
                }
                pendingBackend.push_back(Detail::Shard{shard.owner, shard.index, {handle.Data()}});
                shardTask.bufferHandle = std::move(handle);
                pendingPush.push_back(std::move(shardTask));
            } else if (!shardTask.fromCache) {
                // Flush any pending owned-miss batch before enqueuing a non-owner
                // miss so all owned slots in the batch are marked Ready before
                // TransferStage ever polls another rank's slot (prevents AB-BA deadlock).
                if (!pendingPush.empty()) {
                    auto s = flushPending();
                    if (s.Failure()) [[unlikely]] {
                        RecordLoadSourceShards(i + 1, waitShardCount);
                        RecordFailedShards(nShard - pushedCount);
                        AbortDispatchedTask(task, waiter, pushedCount, s);
                        return;
                    }
                }
                shardTask.bufferHandle = std::move(handle);
                shardTask.enqueueTp = NowTime::Now();
                running_.Push(std::move(shardTask));
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_running_enqueue_total"), 1.0);
                ++pushedCount;
                continue;
            } else if (pendingPush.empty()) {
                // Zero-buffering fast path for cache hits.
                shardTask.bufferHandle = std::move(handle);
                shardTask.enqueueTp = NowTime::Now();
                running_.Push(std::move(shardTask));
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_running_enqueue_total"), 1.0);
                ++pushedCount;
                continue;
            } else {
                shardTask.bufferHandle = std::move(handle);
                pendingPush.push_back(std::move(shardTask));
            }

            if (pendingBackend.size() >= batchTarget || pendingPush.size() >= batchTarget * 2 ||
                i + 1 == nShard) {
                auto s = flushPending();
                if (s.Failure()) [[unlikely]] {
                    RecordLoadSourceShards(i + 1, waitShardCount);
                    RecordFailedShards(nShard - pushedCount);
                    AbortDispatchedTask(task, waiter, pushedCount, s);
                    return;
                }
            }
        }
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_backend_submit_duration_ms"),
                             (NowTime::Now() - startTp) * 1e3);
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_backend_shards_total"),
                             static_cast<double>(backendSubmitCount));
        RecordLoadSourceShards(nShard, waitShardCount);
        PreallocNextShards(task, indexes);
    }
    size_t ComputeBackendBatchSize(size_t nShard) const noexcept
    {
        if (loadBackendBatchSize_ <= 1 || nShard <= 1) { return 1; }
        // Tiny requests submit all misses in one shot; medium requests ramp
        // proportionally (nShard / 8) to preserve backend/H2D pipeline overlap;
        // large requests saturate Posix workers at loadBackendBatchSize_.
        if (nShard <= 8) { return std::min(nShard, loadBackendBatchSize_); }
        return std::min(loadBackendBatchSize_, std::max<size_t>(4, nShard / 8));
    }
    Expected<Detail::TaskHandle> SubmitBackendLoadBatch(const TaskPtr& task,
                                                        Detail::TaskDesc&& backendTask)
    {
        backendTask.brief = "Backend2Cache";
        auto res = backend_->Load(std::move(backendTask));
        if (!res) [[unlikely]] {
            UC_ERROR("Failed({}) to submit load task({}) to backend.", res.Error(), task->id);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_backend_load_submit_errors_total"), 1.0);
        }
        return res;
    }
    void PreallocNextShards(const TaskPtr& task, const std::vector<size_t>& indexes)
    {
        const auto startTp = NowTime::Now();
        for (const auto i : indexes) {
            auto& shard = task->desc[i];
            if (shard.index + 1 != nShardPerBlock_) {
                if (task->desc.distributeBackendLoad) {
                    buffer_->Prealloc(shard.owner, shard.index + 1, true, i % localRankSize_);
                } else {
                    buffer_->Prealloc(shard.owner, shard.index + 1, true);
                }
            }
        }
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_prealloc_duration_ms"),
                             (NowTime::Now() - startTp) * 1e3);
    }
    static std::vector<size_t> RearrangeIndex(size_t n, size_t iProc, size_t nProc)
    {
        std::vector<size_t> order;
        order.reserve(n);
        for (size_t r = 0; r < nProc; ++r) {
            size_t slice = (iProc + r) % nProc;
            for (size_t j = 0;; ++j) {
                size_t i = slice + j * nProc;
                if (i >= n) { break; }
                order.push_back(i);
            }
        }
        return order;
    }
    void TransferStage(std::promise<Status>& started)
    {
        auto nameStatus = CpuAffinity::SetCurrentThreadName("ucm_load_h2d");
        if (nameStatus.Failure()) {
            UC_WARN("Failed({}) to set load h2d thread name.", nameStatus);
        }
        StreamT stream;
        auto s = Status::OK();
        if (ioAggregation_) {
            s = stream.SetupIoAggregation(deviceId_, useGdr_);
        } else if (sdmaDirect_) {
            s = stream.SetupSdmaDirect(deviceId_, streamNumber_, useGdr_);
        } else {
            s = stream.Setup(deviceId_, streamNumber_, useGdr_);
        }
        started.set_value(s);
        if (s.Failure()) [[unlikely]] { return; }
        BindCpuAffinity();
        running_.ConsumerLoop(stopTransfer_, &LoadQ::TransferOneTask, this, stream);
        (void)stopTransfer_.load(std::memory_order_acquire);
        ShardTask remaining;
        while (running_.TryPop(remaining)) {
            failureSet_->Insert(remaining.task->id);
            TransferOneTask(stream, std::move(remaining));
        }
        ReleaseHolder(stream);
    }
    Status ValidateTokenFilter(const TaskPtr& task) const
    {
        const auto nShard = task->desc.size();
        if (task->filter.size() != nShard) {
            return Status::InvalidParam("filter size({}) != shards({})", task->filter.size(),
                                        nShard);
        }
        for (size_t i = 0; i < nShard; ++i) {
            const auto& tokenFilter = task->filter[i];
            if (tokenFilter.ranges.size() != tensorSizes_.size()) {
                return Status::InvalidParam("shard({}) tensor filter size({}) != tensorSizes({})",
                                            task->desc[i].index, tokenFilter.ranges.size(),
                                            tensorSizes_.size());
            }
            for (size_t t = 0; t < tokenFilter.ranges.size(); ++t) {
                const auto tensorSize = tensorSizes_[t];
                for (const auto& range : tokenFilter.ranges[t]) {
                    if (range.length == 0) {
                        return Status::InvalidParam("shard({}) tensor({}) has empty token range",
                                                    task->desc[i].index, t);
                    }
                    if (range.offset >= tensorSize || range.length > tensorSize - range.offset) {
                        return Status::InvalidParam(
                            "shard({}) tensor({}) range({},{}) exceeds size({})",
                            task->desc[i].index, t, range.offset, range.length, tensorSize);
                    }
                }
            }
        }
        return Status::OK();
    }
    void TransferOneTask(StreamT& stream, ShardTask&& task)
    {
        const auto runningQueueWaitMs = (NowTime::Now() - task.enqueueTp) * 1e3;
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_shard_running_queue_wait_ms"),
                             runningQueueWaitMs);
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_running_dequeue_total"), 1.0);
        if (task.task->desc.memoryType == Detail::TaskDesc::MemoryType::DDR) {
            TransferDdr(std::move(task));
            return;
        }
        if (failureSet_->Contains(task.task->id)) {
            ClearH2dBatch();
            DiscardFailedShard(task);
            FinishShard(stream, std::move(task), Status::Error());
            return;
        }
        // Flush any already-ready H2D batch before blocking on backend I/O or
        // another rank's slot so DMA runs in parallel with the wait.
        const bool mayWait =
            !task.batchedOwner &&
            (task.backendTaskHandle != 0 ||
             !task.bufferHandle.has_value() ||
             task.bufferHandle->GetState() != SlotState::Ready);
        auto s = Status::OK();
        if (mayWait && !h2dBatchSizes_.empty()) { s = FlushH2dBatch(stream); }
        if (s.Success()) { s = WaitShardReady(task); }
        if (s.Success() && task.firstShard && task.task->desc.prerequisiteHandle != 0) {
            // CopyStream applies the dependency to every rotating copy stream.
            s = stream.WaitEvent(Trans::Event{task.task->desc.prerequisiteHandle});
            if (s.Failure()) [[unlikely]] {
                UC_ERROR("Failed({}) to wait prerequisite event for load task({}).", s,
                         task.task->id);
            }
        }
        if (s.Success()) { s = ScatterShard(stream, task); }
        if (s.Failure()) [[unlikely]] {
            ClearH2dBatch();
            RecordShardResults(holder_, &task, false);
            FinishShard(stream, std::move(task), s);
            return;
        }
        if (!task.waiter) {
            holder_.push_back(std::move(task));
            return;
        }
        s = SynchronizeH2d(stream, task);
        RecordShardResults(holder_, &task, s.Success());
        holder_.clear();
        FinishShard(stream, std::move(task), s);
    }
    void TransferDdr(ShardTask&& task)
    {
        if (failureSet_->Contains(task.task->id)) {
            DiscardFailedShard(task);
            FinishDdrShard(std::move(task), Status::Error());
            return;
        }
        auto s = WaitShardReady(task);
        if (s.Success()) { s = CopyDdrShard(task); }
        RecordShardResults({}, &task, s.Success());
        FinishDdrShard(std::move(task), s);
    }
    Status CopyDdrShard(ShardTask& task)
    {
        if (!task.bufferHandle->HostAccessible()) {
            UC_ERROR("DDR load task({}) shard is not host-accessible.", task.task->id);
            return Status::Error("ddr load on host-inaccessible slot");
        }
        auto* src = task.bufferHandle->Data();
        auto* dst = task.shard->addrs.empty() ? nullptr : task.shard->addrs.front();
        if (src == nullptr || dst == nullptr || task.shard->addrs.size() != 1) [[unlikely]] {
            UC_ERROR("DDR load shard({}) requires one host address.", task.shard->index);
            return Status::InvalidParam();
        }
        if (task.task->type == Task::Type::LOAD_ON_TOKEN) {
            return SpliceTokenRanges(src, static_cast<std::byte*>(dst), task);
        }
        std::memcpy(dst, src, shardSize_);
        return Status::OK();
    }
    Status SpliceTokenRanges(void* src, std::byte* dst, const ShardTask& task) const
    {
        const auto& tokenFilter = task.task->filter[task.filterIndex];
        auto* bytes = static_cast<const std::byte*>(src);
        size_t tensorBase = 0;
        for (size_t t = 0; t < tokenFilter.ranges.size(); ++t) {
            for (const auto& range : tokenFilter.ranges[t]) {
                std::memcpy(dst + range.dstOffset, bytes + tensorBase + range.offset, range.length);
            }
            tensorBase += tensorSizes_[t];
        }
        return Status::OK();
    }
    void FinishDdrShard(ShardTask&& task, const Status& s)
    {
        if (s.Failure()) [[unlikely]] {
            task.task->Fail(s);
            failureSet_->Insert(task.task->id);
        }
        if (task.waiter) { task.waiter->Done(); }
    }
    void DiscardFailedShard(ShardTask& task)
    {
        size_t failedShards = holder_.size();
        if (task.bufferHandle.has_value()) {
            if (task.bufferHandle->GetState() != SlotState::Ready) {
                task.bufferHandle->MarkFailed();
            }
            ++failedShards;
        }
        if (failedShards > 0) { RecordFailedShards(failedShards); }
    }
    Status WaitShardReady(ShardTask& task)
    {
        if (task.batchedOwner) {
            // The batch leader already waited on the shared backendTaskHandle
            // earlier in this FIFO queue and succeeded (failure inserts task->id
            // into failureSet_ before we reach WaitShardReady).
            task.bufferHandle->MarkReady();
            return Status::OK();
        }
        if (task.backendTaskHandle != 0) {
            const auto waitStartTp = NowTime::Now();
            auto s = backend_->Wait(task.backendTaskHandle);
            const auto backendWaitMs = (NowTime::Now() - waitStartTp) * 1e3;
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_shard_backend_wait_ms"), backendWaitMs);
            task.task->totalBackendWaitMs += backendWaitMs;
            if (s.Failure()) [[unlikely]] {
                UC_ERROR("Failed({}) to wait backend({}) for load task({}).", s,
                         task.backendTaskHandle, task.task->id);
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_backend_load_wait_errors_total"),
                                     1.0);
                task.bufferHandle->MarkFailed();
                return s;
            }
            task.bufferHandle->MarkReady();
            return Status::OK();
        }
        const auto readyWaitStartTp = NowTime::Now();
        auto s = Status::OK();
        for (;;) {
            auto state = task.bufferHandle->GetState();
            if (state == SlotState::Ready) { break; }
            if (state == SlotState::Failed || failureSet_->Contains(task.task->id)) {
                s = Status::Error();
                break;
            }
            std::this_thread::yield();
        }
        const auto readyWaitMs = (NowTime::Now() - readyWaitStartTp) * 1e3;
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_shard_ready_wait_ms"), readyWaitMs);
        task.task->totalReadyWaitMs += readyWaitMs;
        return s;
    }
    Status ScatterShard(StreamT& stream, ShardTask& task)
    {
        if constexpr (HasHostToDeviceBatchAsync<StreamT>::value) {
            if (!ioAggregation_ && !sdmaDirect_ && task.bufferHandle->HostAccessible() &&
                loadH2dBatchSize_ > 1 && stream.SupportsBatchCopy()) {
                constexpr size_t kMaxH2dBatchFragments = 256;
                auto* hostBase = static_cast<int8_t*>(task.bufferHandle->Data());
                void** dsts = task.shard->addrs.data();
                size_t offset = 0;
                for (size_t i = 0; i < tensorSizes_.size(); ++i) {
                    const size_t sz = tensorSizes_[i];
                    if (sz != 0 && dsts[i] != nullptr) {
                        h2dBatchSrcs_.push_back(static_cast<void*>(hostBase + offset));
                        h2dBatchDsts_.push_back(dsts[i]);
                        h2dBatchSizes_.push_back(sz);
                    }
                    offset += sz;
                }
                h2dBatchTask_ = task.task;
                ++h2dBatchShards_;
                if (task.waiter != nullptr || h2dBatchShards_ >= loadH2dBatchSize_ ||
                    h2dBatchSizes_.size() >= kMaxH2dBatchFragments || running_.Empty()) {
                    return FlushH2dBatch(stream);
                }
                return Status::OK();
            }
        }
        if (!h2dBatchSizes_.empty()) {
            auto flushStatus = FlushH2dBatch(stream);
            if (flushStatus.Failure()) [[unlikely]] { return flushStatus; }
        }
        const auto startTp = NowTime::Now();
        /* SDMA Direct feeds device descriptors, so the host side has to be the
         * device-visible alias rather than the CPU address. */
        void* hostSrc =
            sdmaDirect_ ? task.bufferHandle->HostMappedData() : task.bufferHandle->Data();
        auto s =
            task.bufferHandle->HostAccessible()
                ? stream.HostToDeviceScatterAsync(hostSrc, task.shard->addrs.data(), tensorSizes_)
                : stream.DeviceToDeviceScatterAsync(task.bufferHandle->DeviceData(),
                                                    task.shard->addrs.data(), tensorSizes_);
        const auto h2dSubmitMs = (NowTime::Now() - startTp) * 1e3;
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_h2d_submit_ms"), h2dSubmitMs);
        task.task->totalH2dSubmitMs += h2dSubmitMs;
        if (s.Failure()) [[unlikely]] {
            UC_ERROR("Failed({}) to copy shard for load task({}).", s, task.task->id);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_h2d_errors_total"), 1.0);
        }
        return s;
    }
    Status FlushH2dBatch(StreamT& stream)
    {
        if (h2dBatchSizes_.empty()) {
            ClearH2dBatch();
            return Status::OK();
        }
        if constexpr (HasHostToDeviceBatchAsync<StreamT>::value) {
            const auto startTp = NowTime::Now();
            auto s = stream.HostToDeviceBatchAsync(h2dBatchSrcs_, h2dBatchDsts_, h2dBatchSizes_);
            const auto h2dSubmitMs = (NowTime::Now() - startTp) * 1e3;
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_h2d_submit_ms"), h2dSubmitMs);
            if (h2dBatchTask_) { h2dBatchTask_->totalH2dSubmitMs += h2dSubmitMs; }
            if (s.Failure()) [[unlikely]] {
                UC_ERROR("Failed({}) to batch-copy {} shards for load task({}).", s,
                         h2dBatchShards_, h2dBatchTask_ ? h2dBatchTask_->id : 0);
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_h2d_errors_total"), 1.0);
            }
            ClearH2dBatch();
            return s;
        } else {
            (void)stream;
            ClearH2dBatch();
            return Status::OK();
        }
    }
    void ClearH2dBatch() noexcept
    {
        h2dBatchSrcs_.clear();
        h2dBatchDsts_.clear();
        h2dBatchSizes_.clear();
        h2dBatchTask_.reset();
        h2dBatchShards_ = 0;
    }
    Status SynchronizeH2d(StreamT& stream, const ShardTask& task)
    {
        const auto startTp = NowTime::Now();
        auto s = stream.Synchronize();
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_h2d_sync_ms"),
                             (NowTime::Now() - startTp) * 1e3);
        if (s.Failure()) [[unlikely]] {
            UC_ERROR("Failed({}) to sync stream for load task({}).", s, task.task->id);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_h2d_errors_total"), 1.0);
        }
        return s;
    }
    void FinishShard(StreamT& stream, ShardTask&& task, const Status& s)
    {
        if (s.Failure()) [[unlikely]] {
            task.task->Fail(s);
            failureSet_->Insert(task.task->id);
            ReleaseHolder(stream);
        }
        if (task.waiter) { task.waiter->Done(); }
    }
    void ReleaseHolder(StreamT& stream)
    {
        ClearH2dBatch();
        if (holder_.empty()) { return; }
        stream.Synchronize();
        holder_.clear();
    }
    void RecordShardResults(const std::vector<ShardTask>& tasks, const ShardTask* extra,
                            bool success) const
    {
        size_t cache = 0;
        size_t posix = 0;
        for (auto& t : tasks) { t.fromCache ? ++cache : ++posix; }
        if (extra != nullptr) { extra->fromCache ? ++cache : ++posix; }
        if (!success) {
            RecordFailedShards(cache + posix);
            return;
        }
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_success_shards_total"),
                             static_cast<double>(cache));
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_posix_load_success_shards_total"),
                             static_cast<double>(posix));
    }
    void RecordLoadSourceShards(size_t total, size_t wait) const
    {
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_shards_total"),
                             static_cast<double>(total));
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_wait_shards_total"),
                             static_cast<double>(wait));
    }
    void RecordFailedShards(size_t count) const
    {
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_failed_shards_total"),
                             static_cast<double>(count));
    }
    std::optional<std::chrono::milliseconds> RemainingTimeout(const WaiterPtr& waiter) const
    {
        if (timeoutMs_ == 0) { return std::nullopt; }
        const auto elapsed = std::chrono::duration<double>(NowTime::Now() - waiter->startTp);
        const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed);
        const auto budget = std::chrono::milliseconds(timeoutMs_);
        if (elapsedMs >= budget) { return std::chrono::milliseconds{0}; }
        return budget - elapsedMs;
    }
    void AbortDispatchedTask(const TaskPtr& task, const WaiterPtr& waiter, size_t dispatched,
                             const Status& status)
    {
        task->Fail(status);
        failureSet_->Insert(task->id);
        if (dispatched == 0) {
            waiter->Done();
            return;
        }
        // Push a task with waiter to cleanup related resources in TransferOneTask
        ShardTask abortTask;
        abortTask.task = task;
        abortTask.waiter = waiter;
        abortTask.enqueueTp = NowTime::Now();
        running_.Push(std::move(abortTask));
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_running_enqueue_total"), 1.0);
    }
    void FailTask(const TaskPtr& task, const WaiterPtr& waiter)
    {
        failureSet_->Insert(task->id);
        waiter->Done();
    }
    void DrainWaiting()
    {
        TaskPair pair;
        while (waiting_.TryPop(pair)) {
            UC_WARN("Cache2 load task({}) discarded on close.", pair.first->id);
            failureSet_->Insert(pair.first->id);
            pair.second->Done();
        }
    }
    void BindCpuAffinity() const
    {
        if (cpuAffinityCores_.empty()) { return; }
        auto s = CpuAffinity::SetCpuAffinity4CurrentThread(cpuAffinityCores_);
        if (s.Failure()) { UC_WARN("Failed({}) to set cache load affinity.", s); }
    }
    void DrainRunning()
    {
        ShardTask shardTask;
        while (running_.TryPop(shardTask)) {
            UC_WARN("Cache2 load task({}) shard discarded on close.", shardTask.task->id);
            failureSet_->Insert(shardTask.task->id);
            if (shardTask.waiter) { shardTask.waiter->Done(); }
        }
    }
};

}  // namespace UC::Cache2
