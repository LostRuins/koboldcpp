#include "run_plan.h"

#include <algorithm>
#include <set>

#include "context.h"
#include "core/ggml_extend_backend.h"
#include "core/util.h"
#include "executor.h"
#include "model_value.h"

namespace sd::dgl {
    static constexpr size_t MiB = 1024ULL * 1024;

    static size_t add_size(size_t a, size_t b) {
        return b > SIZE_MAX - a ? SIZE_MAX : a + b;
    }

    static int priority(Kind kind) {
        switch (kind) {
            case Kind::Denoiser:
                return 0;
            case Kind::TextEncoder:
                return 1;
            case Kind::VAE:
                return 2;
            default:
                return 3;
        }
    }

    static bool empty_argument(const Values& args, const char* name) {
        const auto found = args.find(name);
        return found != args.end() && trim(found->second.scalar.template get<std::string>()).empty();
    }

    RunPlan::RunPlan(const Graph& graph, RunState& state)
        : graph_(graph), state_(state), enabled_(state.context.auto_fit()), vae_preview_(state.events.previews_enabled() && (state.events.callbacks().mode == PREVIEW_VAE || state.events.callbacks().mode == PREVIEW_TAE)) {
        if (graph.resources.empty())
            return;
        if (std::any_of(graph.resources.begin(), graph.resources.end(), [](const auto& call) {
                return is_model_kind(call.operation->second.output.type.kind) && empty_argument(call.arguments, "backend");
            })) {
            SDBackendManager backends(state.context.backends);
            default_backend_ = enabled_ ? sd::weights::select_default_backend(state.context.models->max_vram(), [&](auto device, auto free, auto total) {
                return state.context.models->available_vram_for_fit(backends.existing_backend(device), free, total);
            })
                                        : sd_backend_resolve_name("");
        }
        if (!enabled_)
            return;
        for (const auto& call : graph.resources) {
            state.events.check_cancelled();
            if (call.deferred)
                continue;
            try {
                auto args  = call.arguments;
                auto value = load_resource(call.expression, *call.operation, args);
                add_model(call, value);
                prepared_.emplace(call.expression, std::move(value));
            } catch (const std::bad_alloc&) {
                throw;
            } catch (const Error& error) {
                if (error.status == SD_STATUS_CANCELLED)
                    throw;
                throw Error(error.status, "line " + std::to_string(call.expression->line) + ", column " +
                                              std::to_string(call.expression->column) + ": " + error.what());
            } catch (const std::exception& error) {
                throw Error(SD_STATUS_LOAD_FAILED, "line " + std::to_string(call.expression->line) + ", column " +
                                                       std::to_string(call.expression->column) + ": " + error.what());
            }
        }
        update_budgets();
        place_models();
        if (!models_.empty()) {
            LOG_VERBOSE("auto-fit plan: %zu models, %zu phases, %.2f MiB RAM for weights", models_.size(), graph.phases.size(), ram_budget_ / double(MiB));
            for (const auto& [device, budget] : budgets_)
                LOG_VERBOSE("  %s: available weight/compute budget %.2f MiB", budget.name.c_str(), budget.bytes / double(MiB));
            for (const auto& entry : models_) {
                const auto& memory = entry.memory;
                const auto compute = memory.compute_backends.empty() ? "(none)" : ggml_backend_name(memory.compute_backends.front());
                const auto params  = memory.mode == ModelManager::ResidencyMode::Disk ? "disk" : memory.params_backend ? ggml_backend_name(memory.params_backend)
                                                                                                                       : "(none)";
                LOG_VERBOSE("  %s: %.2f MiB params, compute %s, params %s", entry.name.c_str(), memory.params_bytes / double(MiB), compute, params);
            }
            for (const auto& phase : graph.phases) {
                std::string names;
                std::set<size_t> seen;
                for (const auto& use : phase.resources) {
                    const auto found = origins_.find(use.resource);
                    if (active(use) && found != origins_.end() && seen.insert(found->second).second) {
                        if (!names.empty())
                            names += ", ";
                        names += models_[found->second].name;
                    }
                }
                LOG_VERBOSE("  phase %s: %s", phase.name.c_str(), names.empty() ? "(deferred)" : names.c_str());
            }
        }
        update_priorities();
    }

    RunPlan::~RunPlan() {
        state_.context.models->residency().set_model_prefetch(SIZE_MAX);
        state_.context.models->set_weight_use_priorities({});
    }

    Value RunPlan::load_resource(const Expr* expression, const Registry::Entry& operation, Values& args) {
        auto backend = args.find("backend");
        if (is_model_kind(operation.second.output.type.kind) && backend != args.end() &&
            trim(backend->second.scalar.get<std::string>()).empty()) {
            auto name = default_backend_;
            if (const auto origin = origins_.find(expression); origin != origins_.end() && !models_[origin->second].backend.empty())
                name = models_[origin->second].backend;
            if (!name.empty())
                backend->second = Value::literal(name);
        }
        return state_.context.load(operation, args, true);
    }

    size_t RunPlan::add_model(const Graph::ResourceCall& call, const Value& value) {
        if (!is_model_kind(value.type().kind) || !value.model_source)
            return SIZE_MAX;
        const auto& key              = value.model_source->key;
        const bool compute_automatic = empty_argument(call.arguments, "backend");
        const auto identity          = std::make_pair(key, compute_automatic);
        const auto found             = identities_.find(identity);
        size_t index;
        if (found == identities_.end()) {
            auto& model          = model_from_value(value);
            auto memory          = model.model_weights->memory();
            const auto forced    = call.arguments.find("params_backend");
            const bool automatic = !memory.split && (forced == call.arguments.end() || trim(forced->second.scalar.get<std::string>()).empty());
            const auto kind      = value.type().kind;
            const auto reserve   = kind == Kind::Denoiser || kind == Kind::TextEncoder ? 2048 * MiB : 1024 * MiB;
            index                = models_.size();
            models_.push_back({key, call.expression->name, kind, std::move(memory), model.model_weights->id(), reserve, automatic, compute_automatic});
            identities_[identity] = index;
        } else {
            index             = found->second;
            models_[index].id = model_from_value(value).model_weights->id();
        }
        origins_[call.expression] = index;
        return index;
    }

    bool RunPlan::active(const Graph::ResourceUse& use) const {
        return !use.preview || vae_preview_;
    }

    void RunPlan::update_budgets() {
        SDBackendManager backends(state_.context.backends);
        budgets_.clear();
        const auto& models = *state_.context.models;
        ram_budget_        = models.available_ram_for_fit().weights;
        // GPU budgets only steer modules computed on a GPU. Querying a GPU's memory creates its
        // driver context, which holds VRAM, so CPU-only plans skip the query.
        const bool uses_gpu = std::any_of(models_.begin(), models_.end(), [](const ModelEntry& entry) {
            return std::any_of(entry.memory.compute_backends.begin(), entry.memory.compute_backends.end(),
                               [](ggml_backend_t backend) { return !sd_backend_is_cpu(backend); });
        });
        if (!uses_gpu)
            return;
        for (const auto& budget : sd::weights::gpu_device_budgets(models.max_vram(), [&](auto device, auto free, auto total) {
                 return models.available_vram_for_fit(backends.existing_backend(device), free, total);
             })) {
            budgets_[sd::weights::physical_device_key(budget.device)] = budget;
        }
    }

    bool RunPlan::move_model(size_t index, const std::string& backend) {
        const auto previous    = models_[index].backend;
        models_[index].backend = backend;
        bool moved             = false;
        try {
            for (const auto& call : graph_.resources) {
                const auto origin = origins_.find(call.expression);
                if (call.deferred || origin == origins_.end() || origin->second != index)
                    continue;
                auto args  = call.arguments;
                auto value = load_resource(call.expression, *call.operation, args);
                if (!is_model_kind(value.type().kind) || !value.model_source)
                    continue;
                auto& entry = models_[index];
                identities_.erase({entry.key, entry.compute_automatic});
                entry.key                                         = value.model_source->key;
                identities_[{entry.key, entry.compute_automatic}] = index;
                entry.memory                                      = model_from_value(value).model_weights->memory();
                entry.id                                          = model_from_value(value).model_weights->id();
                prepared_[call.expression]                        = std::move(value);
                moved                                             = true;
            }
        } catch (const Error& error) {
            if (error.status == SD_STATUS_CANCELLED)
                throw;
            LOG_WARN("auto-fit cannot move %s to %s: %s", models_[index].name.c_str(), backend.c_str(), error.what());
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception& error) {
            LOG_WARN("auto-fit cannot move %s to %s: %s", models_[index].name.c_str(), backend.c_str(), error.what());
        }
        if (!moved)
            models_[index].backend = previous;
        return moved;
    }

    void RunPlan::place_models() {
        std::vector<size_t> order;
        for (size_t i = 0; i < models_.size(); ++i) {
            auto cached = state_.context.resources.find({models_[i].key, {}});
            if (cached != state_.context.resources.end() && cached->second.value.lock())
                order.push_back(i);
        }
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const auto& left  = models_[a];
            const auto& right = models_[b];
            if (priority(left.kind) != priority(right.kind))
                return priority(left.kind) < priority(right.kind);
            return left.memory.params_bytes > right.memory.params_bytes;
        });
        auto device_of = [](const ModelEntry& entry) {
            return entry.memory.compute_backends.empty()
                       ? std::string()
                       : sd::weights::physical_device_key(ggml_backend_get_device(entry.memory.compute_backends.front()));
        };
        auto disk = [](const ModelEntry& entry) {
            return entry.memory.mode == ModelManager::ResidencyMode::Disk;
        };
        // Weights stored in RAM count there; their compute device keeps only the reserve.
        auto stored_in_ram = [](const ModelEntry& entry) {
            return entry.memory.params_backend && sd_backend_is_cpu(entry.memory.params_backend);
        };
        struct Usage {
            std::map<std::string, size_t> params, reserve;
            size_t ram = 0;
        };
        auto usage = [&](size_t skip = SIZE_MAX) {
            Usage result;
            // Entries of one cached instance, explicit and automatic, count once.
            std::set<std::string> counted;
            for (auto index : order) {
                const auto& entry = models_[index];
                if (index == skip || entry.memory.compute_backends.empty() || disk(entry))
                    continue;
                if (!counted.insert(entry.key).second)
                    continue;
                // Split layouts are not known yet, so a split component counts in full on every card it uses.
                std::set<std::string> devices;
                for (auto backend : entry.memory.compute_backends) {
                    const auto device = sd::weights::physical_device_key(ggml_backend_get_device(backend));
                    if (budgets_.count(device))
                        devices.insert(device);
                }
                const bool in_ram = devices.empty() || stored_in_ram(entry);
                if (in_ram)
                    result.ram = add_size(result.ram, entry.memory.params_bytes);
                for (const auto& device : devices) {
                    if (!in_ram)
                        result.params[device] = add_size(result.params[device], entry.memory.params_bytes);
                    result.reserve[device] = std::max(result.reserve[device], entry.reserve);
                }
            }
            return result;
        };
        // Weights a GPU cannot hold move to RAM, which also holds the weights of CPU modules.
        auto fits_usage = [&](const Usage& current) {
            size_t overflow = current.ram;
            for (const auto& [device, reserve] : current.reserve) {
                const auto params = current.params.find(device);
                const auto need   = add_size(params == current.params.end() ? 0 : params->second, reserve);
                const auto budget = budgets_.at(device).bytes;
                overflow          = add_size(overflow, need > budget ? need - budget : 0);
            }
            return overflow <= ram_budget_;
        };
        auto fits = [&] { return fits_usage(usage()); };
        // The GPU with the most room that holds all of a module's weights, or none.
        auto target_of = [&](size_t index) {
            const auto& entry = models_[index];
            const auto others = usage(index);
            std::string best;
            size_t best_free = 0;
            for (const auto& [device, budget] : budgets_) {
                // An integrated GPU shares the RAM that this move is meant to free.
                if (device == device_of(entry) || ggml_backend_dev_type(budget.device) == GGML_BACKEND_DEVICE_TYPE_IGPU)
                    continue;
                const auto params  = others.params.count(device) ? others.params.at(device) : 0;
                const auto reserve = std::max(others.reserve.count(device) ? others.reserve.at(device) : 0, entry.reserve);
                const auto used    = add_size(params, reserve);
                const auto free    = budget.bytes > used ? budget.bytes - used : 0;
                if (entry.memory.params_bytes <= free && (best.empty() || free > best_free)) {
                    best      = device;
                    best_free = free;
                }
            }
            return best;
        };
        auto fits_after = [&](size_t index, const std::string& device) {
            const auto& entry = models_[index];
            auto current      = usage(index);
            if (stored_in_ram(entry))
                current.ram = add_size(current.ram, entry.memory.params_bytes);
            else
                current.params[device] = add_size(current.params[device], entry.memory.params_bytes);
            current.reserve[device] = std::max(current.reserve[device], entry.reserve);
            return fits_usage(current);
        };

        // Lower-priority modules move first, and only to a GPU that holds all their weights. A move
        // that alone makes the plan fit goes before one that only reduces the overflow.
        std::set<size_t> tried;
        while (budgets_.size() > 1 && !fits()) {
            std::vector<std::pair<size_t, std::string>> moves;
            for (auto it = order.rbegin(); it != order.rend(); ++it) {
                const auto& entry = models_[*it];
                if (tried.count(*it) || !entry.automatic || !entry.compute_automatic || entry.kind == Kind::Denoiser ||
                    entry.memory.split || entry.memory.compute_backends.size() != 1 || !budgets_.count(device_of(entry)))
                    continue;
                auto target = target_of(*it);
                if (!target.empty())
                    moves.emplace_back(*it, std::move(target));
            }
            if (moves.empty())
                break;
            auto chosen = std::find_if(moves.begin(), moves.end(), [&](const auto& move) { return fits_after(move.first, move.second); });
            if (chosen == moves.end())
                chosen = moves.begin();
            tried.insert(chosen->first);
            move_model(chosen->first, budgets_.at(chosen->second).name);
        }
    }

    void RunPlan::update_priorities() {
        std::map<std::string, size_t> priorities;
        for (const auto& model : models_)
            priorities[model.key] = SIZE_MAX;
        for (size_t phase = current_; phase < graph_.phases.size(); ++phase)
            for (const auto& use : graph_.phases[phase].resources) {
                auto found = origins_.find(use.resource);
                if (active(use) && found != origins_.end()) {
                    auto& next = priorities[models_[found->second].key];
                    next       = std::min(next, phase);
                }
            }
        ModelManager::ResourceId target = 0;
        size_t phase                    = SIZE_MAX;
        for (const auto& model : models_) {
            const auto next = priorities.at(model.key);
            if (next > current_ && next < phase && !model.memory.split) {
                target = model.id;
                phase  = next;
            }
        }
        const bool decode = target && graph_.phases[phase].name == "vae_decode";
        state_.context.models->residency().set_model_prefetch(current_, target, phase, decode);
        if (enabled_)
            state_.context.models->set_weight_use_priorities(std::move(priorities));
    }

    void RunPlan::enter(const Expr* statement, const std::vector<const Expr*>& call_path, bool after) {
        for (size_t i = current_; i < graph_.phases.size(); ++i)
            if (graph_.phases[i].statement == statement && graph_.phases[i].call_path == call_path && graph_.phases[i].after == after) {
                current_ = i;
                update_priorities();
                break;
            }
    }

    void RunPlan::resource_loaded(const Expr* expression, const Value& value) {
        prepared_.erase(expression);
        for (const auto& call : graph_.resources) {
            if (call.expression != expression)
                continue;
            const auto origin = origins_.find(expression);
            const auto before = origin == origins_.end() ? 0 : models_[origin->second].id;
            const auto index  = add_model(call, value);
            if (index == SIZE_MAX)
                break;
            auto current       = model_from_value(value).model_weights->memory();
            auto& entry        = models_[index];
            const bool changed = before != entry.id || current.params_bytes != entry.memory.params_bytes ||
                                 current.compute_backends != entry.memory.compute_backends;
            entry.memory       = std::move(current);
            if (changed) {
                update_priorities();
                LOG_DEBUG("updated the remaining plan for %s", entry.name.c_str());
            }
            break;
        }
    }
}
