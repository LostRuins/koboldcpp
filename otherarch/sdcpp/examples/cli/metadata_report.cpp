#include "metadata_report.h"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#include "common/log.h"
#include "json.hpp"
#include "stable-diffusion.h"

using json = nlohmann::json;

static std::string abbreviate(const std::string& value, bool brief) {
    if (!brief || value.size() <= 240)
        return value;
    return value.substr(0, 240) + "...";
}

static void print_json_value(std::ostream& out, const std::string& key, const json& value, int indent, bool brief) {
    const std::string prefix(indent, ' ');
    if (value.is_string()) {
        out << prefix << key << ": " << abbreviate(value.get<std::string>(), brief) << "\n";
        return;
    }
    if (value.is_primitive()) {
        out << prefix << key << ": " << value.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
        return;
    }
    if (value.is_array()) {
        out << prefix << key << ":\n";
        for (const auto& item : value) {
            if (item.is_string()) {
                out << prefix << "  - " << abbreviate(item.get<std::string>(), brief) << "\n";
            } else if (item.is_primitive()) {
                out << prefix << "  - " << item.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
            } else {
                out << prefix << "  -\n";
                for (auto it = item.begin(); it != item.end(); ++it)
                    print_json_value(out, it.key(), it.value(), indent + 4, brief);
            }
        }
        return;
    }
    out << prefix << key << ":\n";
    for (auto it = value.begin(); it != value.end(); ++it)
        print_json_value(out, it.key(), it.value(), indent + 2, brief);
}

static void print_text_report(const std::string& path, const json& report, bool brief, std::ostream& out) {
    out << "File: " << path << "\n";
    out << "Format: " << report.value("format", "unknown") << "\n\n";
    const auto& entries = report["entries"];
    if (entries.empty()) {
        out << "No metadata entries found.\n";
        return;
    }
    for (const auto& entry : entries) {
        const auto type   = entry.value("entry_type", "");
        const auto name   = entry.value("name", entry.value("marker", "unknown"));
        const char* label = type == "chunk"     ? "Chunk"
                            : type == "tag"     ? "Tag"
                            : type == "element" ? "Element"
                            : type == "box"     ? "Box"
                                                : "Segment";
        out << label << ": " << name << "\n";
        for (auto it = entry.begin(); it != entry.end(); ++it) {
            if (it.key() != "entry_type" && it.key() != "name" && it.key() != "marker")
                print_json_value(out, it.key(), it.value(), 2, brief);
        }
        out << "\n";
    }
}

std::optional<std::string> read_media_metadata(const std::string& path, const std::string& format, bool raw, bool brief, bool structural) {
    const auto file_path = std::filesystem::u8path(path);
    std::error_code ec;
    const bool regular = std::filesystem::is_regular_file(file_path, ec);
    const auto size    = regular ? std::filesystem::file_size(file_path, ec) : 0;
    std::ifstream file(file_path, std::ios::binary);
    if (!regular || ec || !file) {
        LOG_ERROR("failed to open file: %s", path.c_str());
        return std::nullopt;
    }
    std::vector<char> data(static_cast<size_t>(size));
    if (!file.read(data.data(), static_cast<std::streamsize>(data.size()))) {
        LOG_ERROR("failed to read file: %s", path.c_str());
        return std::nullopt;
    }
    const char* text = sd_read_media_metadata(data.data(), data.size(), raw);
    if (!text) {
        LOG_ERROR("cannot read media metadata: %s", sd_get_last_error());
        return std::nullopt;
    }
    auto report = json::parse(text);
    if (report.value("format", "") == "unknown") {
        LOG_ERROR("unsupported media format; only PNG, JPEG, WebP, AVI, WebM, Matroska, and MP4 are supported");
        return std::nullopt;
    }
    auto entries = json::array();
    for (auto& entry : report["entries"]) {
        if (structural || entry.value("metadata_like", false)) {
            entry.erase("metadata_like");
            entries.push_back(std::move(entry));
        }
    }
    report["entries"] = std::move(entries);
    std::ostringstream output;
    if (format == "json") {
        report["file"] = path;
        output << report.dump(2, ' ', false, json::error_handler_t::replace) << "\n";
    } else {
        print_text_report(path, report, brief, output);
    }
    return output.str();
}
