// Single-backend subset of Audio.cpp PreparedGraph used by offline ACE Music.
// The execution context and any external weights must outlive this owner.
// Only persistent tensors and external weights may be shared across graphs.
#pragma once

#include "engine/framework/core/execution_context.h"
#include <ggml-alloc.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::core {

struct PreparedGraphConfig {
    std::string label;
    size_t metadata_bytes;
    size_t graph_nodes;
    size_t persistent_metadata_bytes = 0;
};

class PreparedGraph {
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    struct Entry {
        std::string label;
        ggml_cgraph * graph;
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator{nullptr, ggml_gallocr_free};
        HostGraphPlan plan;

        Entry(std::string name, ggml_cgraph * g) : label(std::move(name)), graph(g) {}
    };

    const ExecutionContext & execution_;
    const PreparedGraphConfig config_;
    Context context_{nullptr, ggml_free};
    Context persistent_{nullptr, ggml_free};
    ModuleBuildContext build_{}, state_{};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{nullptr, ggml_backend_buffer_free};
    // HostGraphPlan owns a raw handle. Keep entries stable across vector growth.
    std::vector<std::unique_ptr<Entry>> entries_;
    bool allocated_ = false;
    bool releasable_ = false;

    void discard_storage() {
        ggml_backend_synchronize(execution_.backend());
        for (auto & entry : entries_) {
            entry->plan.reset();
            release_backend_graph_resources(execution_.backend(), entry->graph, true);
        }
        for (auto & entry : entries_) entry->allocator.reset();
        buffer_.reset();
        allocated_ = releasable_ = false;
    }

    void prepare(bool releasable) {
        if (entries_.front()->allocator || (persistent_ && !buffer_))
            throw std::logic_error(config_.label + ": invalid graph allocation order");

        // Reserve every layout before assigning any tensor pointers. Children
        // grow the same pool, including each chunk on multi-buffer devices.
        auto backend = execution_.backend();
        for (auto & entry : entries_) {
            auto parent = entries_.front()->allocator.get();
            entry->allocator.reset(parent ? ggml_gallocr_new_child(parent)
                : ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
            if (!entry->allocator || !ggml_gallocr_reserve(entry->allocator.get(), entry->graph))
                throw std::runtime_error(entry->label + ": cannot reserve graph workspace");
        }
        for (auto & entry : entries_) {
            if (!ggml_gallocr_alloc_graph(entry->allocator.get(), entry->graph))
                throw std::runtime_error(entry->label + ": cannot allocate graph");
        }
        for (auto & entry : entries_) {
            if (!ggml_gallocr_can_reuse(entry->allocator.get()))
                throw std::runtime_error(entry->label + ": backend invalidated shared workspace");
            prepare_host_graph_plan(execution_, entry->graph, entry->plan);
        }
        allocated_ = true;
        releasable_ = releasable;
    }

public:
    using GraphId = size_t;
    PreparedGraph(const ExecutionContext & execution, PreparedGraphConfig config)
        : execution_(execution), config_(std::move(config)) {
        if (!config_.metadata_bytes || !config_.graph_nodes)
            throw std::invalid_argument("Missing graph capacity");
        context_.reset(ggml_init({config_.metadata_bytes, nullptr, true}));
        if (!context_) throw std::runtime_error(config_.label + ": cannot allocate graph metadata");
        build_ = {context_.get(), config_.label.c_str(), execution_.backend_type()};
        add_graph(config_.label);
    }

    ~PreparedGraph() { if (entries_.front()->allocator || buffer_) discard_storage(); }
    PreparedGraph(const PreparedGraph &) = delete;
    PreparedGraph & operator=(const PreparedGraph &) = delete;

    ModuleBuildContext & build_context() noexcept { return build_; }
    ggml_cgraph * graph(GraphId id = 0) const { return entries_.at(id)->graph; }
    bool allocated() const noexcept { return allocated_; }

    GraphId add_graph(std::string name, size_t nodes = 0) {
        if (!entries_.empty() && entries_.front()->allocator)
            throw std::logic_error(config_.label + ": cannot extend allocated graphs");
        auto g = ggml_new_graph_custom(context_.get(), nodes ? nodes : config_.graph_nodes, false);
        entries_.push_back(std::make_unique<Entry>(std::move(name), g));
        return entries_.size() - 1;
    }

    ModuleBuildContext & persistent_build_context() {
        if (!config_.persistent_metadata_bytes || buffer_ || entries_.front()->allocator)
            throw std::logic_error(config_.label + ": cannot declare persistent state");
        if (!persistent_) {
            persistent_.reset(ggml_init({config_.persistent_metadata_bytes, nullptr, true}));
            if (!persistent_) throw std::runtime_error(config_.label + ": cannot allocate persistent metadata");
            state_ = {persistent_.get(), config_.label.c_str(), execution_.backend_type()};
        }
        return state_;
    }

    void allocate_persistent() {
        if (!persistent_ || buffer_ || !ggml_get_first_tensor(persistent_.get()))
            throw std::logic_error(config_.label + ": expected unallocated persistent tensors");
        buffer_.reset(ggml_backend_alloc_ctx_tensors(persistent_.get(), execution_.backend()));
        if (!buffer_) throw std::runtime_error(config_.label + ": cannot allocate persistent state");
    }

    void clear_persistent() {
        if (!buffer_) throw std::logic_error(config_.label + ": missing persistent storage");
        ggml_backend_synchronize(execution_.backend());
        ggml_backend_buffer_clear(buffer_.get(), 0);
    }

    void allocate() { prepare(false); }
    void allocate_releasable() { prepare(true); }

    void release_buffers() {
        if (!releasable_) throw std::logic_error(config_.label + ": buffers are not releasable");
        discard_storage();
        // Both contexts are metadata-only. Rebind local views too, including
        // views of external weights which may move between generation stages.
        for (auto ctx : {context_.get(), persistent_.get()}) {
            if (!ctx) continue;
            for (auto t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
                t->data = nullptr;
                t->buffer = nullptr;
                t->extra = nullptr;
            }
        }
    }

    void compute(GraphId id = 0) {
        if (!allocated_) throw std::logic_error(config_.label + ": graphs are not allocated");
        auto & entry = *entries_.at(id);
        if (compute_graph(execution_, entry.graph, entry.plan, entry.label.c_str()) != GGML_STATUS_SUCCESS)
            throw std::runtime_error(entry.label + ": graph execution failed");
    }
};

} // namespace engine::core
