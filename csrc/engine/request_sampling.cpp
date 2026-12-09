#include "request_sampling.hpp"

#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"

#include "../execution/submit.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>

namespace infinilm::engine {

// Request composition for the rank worker. RNG is supplied
// by the caller after forward; sampling remains outside graph recording.
void sample_request_token(
    infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor indices,
    infinilm::runtime::Tensor logits, float random_value,
    float top_p, int top_k, float temperature) {
    using infinilm::runtime::DataType;
    using infinilm::runtime::Device;
    using infinilm::runtime::Tensor;
    runtime.assertOwnerThread();
    INFINILM_ASSERT_TENSORS_SAME_DEVICE(indices, logits);
    if (runtime.device() != logits->device()) {
        throw std::invalid_argument("sampling runtime and tensor devices differ");
    }
    if (runtime.isGraphRecording()) {
        throw std::invalid_argument("sampling cannot be recorded before request RNG is explicit");
    }

    const auto dtype = logits->dtype();
    const auto device_type = logits->device().type();
    const bool batched = logits->ndim() == 2;
    const size_t num_rows = batched ? logits->size(0) : 1;
    const bool greedy = random_value == 0.0f || top_p == 0.0f
                     || top_k == 1 || temperature == 0.0f;
    if (greedy) {
        INFINILM_ASSERT((logits->ndim() == 1 || batched) && logits->numel() > 0);
        INFINILM_ASSERT(indices->numel() == num_rows);
        // Provider Argmax supports the common one-dimensional reduction. Keep
        // each result scalar (including B=1), matching a full-row reduction.
        auto flat_indices = indices->view({num_rows});
        for (size_t row = 0; row < num_rows; ++row) {
            auto row_logits = batched
                                ? logits->narrow({{0, row, 1}})->view({logits->size(1)})
                                : logits;
            auto row_index = flat_indices->narrow({{0, row, 1}})->view({});
            execution::submit<infini::ops::Argmax>(
                runtime, execution::RecordingPolicy::AllowHostReplay,
                infini::ops::Argmax::DefaultConfig(device_type),
                row_logits, std::optional<int64_t>{}, false, row_index);
        }
        return;
    }

    // Validate request scalars and the LM single-row/output-scalar layout.
    INFINILM_ASSERT(logits->ndim() == 1 && logits->numel() > 0 && logits->is_contiguous());
    INFINILM_ASSERT(indices->numel() == 1 && indices->is_contiguous());
    INFINILM_ASSERT(indices->dtype() == DataType::kInt32 || indices->dtype() == DataType::kInt64);
    INFINILM_ASSERT(std::isfinite(random_value));
    INFINILM_ASSERT(std::isfinite(top_p));
    INFINILM_ASSERT(top_k > 0);
    INFINILM_ASSERT(std::isfinite(temperature));
    INFINILM_ASSERT(greedy || temperature > 0.0f);

    // Torch-free NVIDIA builds have no FlashInfer `top_k_top_p_sampling`
    // provider, so use InfiniLM's native CUDA sampling operator, which takes
    // the same (logits, top_k, top_p, temperature, random_value) semantics.
    const auto sampling_config =
        infini::ops::RandomSampleInfinilm::DefaultConfig(device_type);
    auto output = indices->as_strided({1}, {1});
    execution::submit<infini::ops::RandomSampleInfinilm>(
        runtime, execution::RecordingPolicy::AllowHostReplay, sampling_config,
        logits, random_value, top_p, static_cast<int64_t>(top_k), temperature,
        output);
}

} // namespace infinilm::engine
