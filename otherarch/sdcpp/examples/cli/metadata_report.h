#ifndef __SD_EXAMPLES_CLI_METADATA_REPORT_H__
#define __SD_EXAMPLES_CLI_METADATA_REPORT_H__

#include <optional>
#include <string>

std::optional<std::string> read_media_metadata(const std::string& path, const std::string& format, bool raw, bool brief, bool structural);

#endif  // __SD_EXAMPLES_CLI_METADATA_REPORT_H__
