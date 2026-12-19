// Standalone graph lifecycle test. No model files are required.
#include "engine/framework/core/prepared_graph.h"

#include <iostream>
#include <vector>

using namespace engine::core;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("prepared graph check failed");
}

static void test_sequence(const ExecutionContext & execution, int prompt_length) {
    PreparedGraph graphs(execution, {"lm", 1024 * 1024, 128, 16384});
    auto state = ggml_new_tensor_1d(graphs.persistent_build_context().ggml, GGML_TYPE_F32, 2);
    graphs.allocate_persistent();
    auto ctx = graphs.build_context().ggml;
    auto step = graphs.add_graph("step");
    auto input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, prompt_length);
    ggml_set_input(input);
    auto write = ggml_view_1d(ctx, state, 1, sizeof(float));
    ggml_build_forward_expand(graphs.graph(), ggml_cpy(ctx, ggml_sum(ctx, input), write));
    auto read = ggml_view_1d(ctx, state, 1, sizeof(float));
    auto output = ggml_scale(ctx, read, 2.0f);
    ggml_set_output(output);
    ggml_build_forward_expand(graphs.graph(step), output);

    for (int i = 1; i <= 3; ++i) {
        if (i > 1) graphs.allocate_persistent();
        graphs.allocate_releasable();
        check(graphs.allocated());
        graphs.clear_persistent();
        auto evaluate = [&]() {
            graphs.compute(step);
            float value;
            ggml_backend_tensor_get(output, &value, 0, sizeof(value));
            return value;
        };
        check(evaluate() == 0);
        std::vector<float> values(prompt_length, float(i));
        ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
        graphs.compute();
        check(evaluate() == 2 * prompt_length * i);
        check(evaluate() == 2 * prompt_length * i);
        graphs.clear_persistent();
        check(evaluate() == 0);
        graphs.release_buffers();
        check(!graphs.allocated() && !state->data && !read->buffer && !input->data);
        try {
            graphs.compute();
            check(false);
        } catch (const std::logic_error &) {}
    }
}

// Model weights live outside the graph. Releasing decoder storage must
// detach its views without invalidating the underlying weight buffer.
static void test_external_weights(const ExecutionContext & execution) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(
        ggml_init({16384, nullptr, true}), ggml_free);
    auto tensor = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 2);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> storage(
        ggml_backend_alloc_ctx_tensors(weights.get(), execution.backend()), ggml_backend_buffer_free);
    check(storage != nullptr);
    PreparedGraph graph(execution, {"vae", 1024 * 1024, 128});
    auto ctx = graph.build_context().ggml;
    auto view = ggml_view_1d(ctx, tensor, 1, sizeof(float));
    auto result = ggml_sqr(ctx, view);
    ggml_set_output(result);
    ggml_build_forward_expand(graph.graph(), result);
    for (float weight : {3.0f, 5.0f}) {
        ggml_backend_tensor_set(tensor, &weight, sizeof(float), sizeof(float));
        graph.allocate_releasable();
        graph.compute();
        float value;
        ggml_backend_tensor_get(result, &value, 0, sizeof(value));
        check(value == weight * weight);
        graph.release_buffers();
        check(!view->buffer && !view->data && tensor->buffer && tensor->data);
    }
}

int main(int argc, char ** argv) {
    const bool vulkan = argc >= 2 && std::string(argv[1]) == "vulkan";
    const int device = argc == 3 ? std::stoi(argv[2]) : 0;
    ExecutionContext execution({vulkan ? BackendType::Vulkan : BackendType::Cpu, device, 2});
    test_external_weights(execution);
    test_sequence(execution, 1);
    test_sequence(execution, 8192);
    PreparedGraph decoder(execution, {"decoder", 1024 * 1024, 128});
    auto ctx = decoder.build_context().ggml;
    auto input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_input(input);
    auto out = ggml_sqr(ctx, input);
    ggml_set_output(out);
    ggml_build_forward_expand(decoder.graph(), out);
    decoder.allocate();
    float value = 3;
    ggml_backend_tensor_set(input, &value, 0, sizeof(value));
    decoder.compute();
    ggml_backend_tensor_get(out, &value, 0, sizeof(value));
    check(value == 9);
    std::cout << ggml_backend_name(execution.backend()) << " PreparedGraph lifecycle passed\n";
}
