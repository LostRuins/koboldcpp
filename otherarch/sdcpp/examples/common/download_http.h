#ifndef __SD_EXAMPLES_COMMON_DOWNLOAD_HTTP_H__
#define __SD_EXAMPLES_COMMON_DOWNLOAD_HTTP_H__

#include "download.h"

namespace sd::download {

    struct FileEvents {
        std::function<bool()> cancelled;
        std::function<void(const std::string& message)> log;
        std::function<void(int64_t completed, int64_t total, uint64_t transferred)> progress;
    };

    bool fetch_file(const Request& request, const HostCheck& check_host, int threads, const FileEvents& events, const BearerAuth& auth);

}  // namespace sd::download

#endif
