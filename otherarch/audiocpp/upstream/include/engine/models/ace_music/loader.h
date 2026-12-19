#pragma once

#include "engine/framework/runtime/registry.h"

namespace engine::models::ace_music {
std::shared_ptr<runtime::IVoiceModelLoader> make_ace_music_loader();
} // namespace engine::models::ace_music
