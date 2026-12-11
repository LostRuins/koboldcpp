#ifndef __SD_DGL_OUTPUT_PATH_H__
#define __SD_DGL_OUTPUT_PATH_H__

#include <string>

namespace sd::dgl {
    // A file name with one printf-style %d or %0Nd specifier selects the next
    // number after the largest existing match in its directory, starting at 0.
    // %% is a literal percent sign. Paths without a specifier are unchanged.
    std::string resolve_output_path(const std::string& path);
}

#endif  // __SD_DGL_OUTPUT_PATH_H__
