#ifndef __SD_CONDITIONING_LLM_CONDITIONER_H__
#define __SD_CONDITIONING_LLM_CONDITIONER_H__

#include <memory>

#include "model.h"

struct Conditioner;
struct DeviceResidencyManager;
class TokenizerConfig;

namespace sd {

    std::shared_ptr<Conditioner> make_llm_conditioner(ggml_backend_t backend,
                                                      const String2TensorStorage& weights,
                                                      SDVersion version,
                                                      bool enable_vision,
                                                      std::shared_ptr<DeviceResidencyManager> weight_manager,
                                                      const TokenizerConfig& tokenizers);

    std::shared_ptr<Conditioner> make_fibo2_conditioner(ggml_backend_t backend,
                                                        const String2TensorStorage& weights,
                                                        std::shared_ptr<DeviceResidencyManager> weight_manager,
                                                        const TokenizerConfig& tokenizers);

}  // namespace sd

#endif  // __SD_CONDITIONING_LLM_CONDITIONER_H__
