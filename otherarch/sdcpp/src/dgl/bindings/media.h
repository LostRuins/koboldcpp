#ifndef __SD_DGL_BINDINGS_MEDIA_H__
#define __SD_DGL_BINDINGS_MEDIA_H__

#include "dgl/registry.h"

namespace sd::dgl {
    OutputSignature media_signature();
    Value execute_encode_image(Values& args, RunState& state);
    Value execute_encode_video(Values& args, RunState& state);
    Value execute_encode_audio(Values& args, RunState& state);
    Value execute_media_supported_formats(Values& args, RunState& state);
    Value execute_read_metadata(Values& args, RunState& state);
    Value execute_save_media(Values& args, RunState& state);
    std::string media_metadata(const Values& args, const RunState& state);
}

#endif
