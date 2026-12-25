#pragma once

#include "core/ggml_extensions.h"

#ifndef SD_USE_UPSTREAM_GGML
// Inputs are a dense activation, scale/gate table, shift table or residual,
// and one valid table row index per token.
ggml_ext_op_t sd_ggml_indexed_modulation_op(bool residual);
#endif
