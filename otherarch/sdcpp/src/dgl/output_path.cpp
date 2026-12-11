#include "output_path.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <system_error>

#include "core/file_access.h"

namespace sd::dgl {
    namespace {
        struct NumberedName {
            std::string prefix;
            std::string suffix;
            size_t width = 0;
        };

        bool parse_specifier(const std::string& name, size_t start, size_t& end, size_t& width) {
            size_t index = start + 1;
            width        = 0;
            if (index < name.size() && name[index] == '0') {
                ++index;
                const size_t digits = index;
                while (index < name.size() && index - digits < 2 && name[index] >= '0' && name[index] <= '9')
                    width = width * 10 + size_t(name[index++] - '0');
                if (index == digits || width == 0)
                    return false;
            }
            if (index >= name.size() || name[index] != 'd')
                return false;
            end = index + 1;
            return true;
        }

        bool parse_numbered_name(const std::string& name, NumberedName& result) {
            bool numbered = false;
            for (size_t index = 0; index < name.size(); ++index) {
                if (name[index] != '%')
                    continue;
                size_t end = 0, width = 0;
                if (index + 1 < name.size() && name[index + 1] == '%')
                    ++index;
                else if (parse_specifier(name, index, end, width))
                    numbered = true;
            }
            if (!numbered)
                return false;
            std::string* target = &result.prefix;
            for (size_t index = 0; index < name.size(); ++index) {
                if (name[index] != '%') {
                    *target += name[index];
                    continue;
                }
                if (index + 1 < name.size() && name[index + 1] == '%') {
                    *target += '%';
                    ++index;
                    continue;
                }
                size_t end = 0, width = 0;
                if (!parse_specifier(name, index, end, width))
                    throw std::runtime_error("output file name '" + name + "' has an unsupported % sequence; use %d, %0Nd, or %% for a percent sign");
                if (target == &result.suffix)
                    throw std::runtime_error("output file name '" + name + "' can contain only one %d specifier");
                result.width = width;
                target       = &result.suffix;
                index        = end - 1;
            }
            return true;
        }

        bool read_number(const std::string& name, const NumberedName& pattern, uint64_t& number) {
            if (name.size() <= pattern.prefix.size() + pattern.suffix.size() ||
                name.compare(0, pattern.prefix.size(), pattern.prefix) != 0 ||
                name.compare(name.size() - pattern.suffix.size(), pattern.suffix.size(), pattern.suffix) != 0)
                return false;
            const auto digits = name.substr(pattern.prefix.size(), name.size() - pattern.prefix.size() - pattern.suffix.size());
            if (digits.find_first_not_of("0123456789") != std::string::npos)
                return false;
            const auto significant = std::min(digits.find_first_not_of('0'), digits.size());
            if (digits.size() - significant > 18)
                return false;
            number = 0;
            for (size_t index = significant; index < digits.size(); ++index)
                number = number * 10 + uint64_t(digits[index] - '0');
            return true;
        }
    }

    std::string resolve_output_path(const std::string& path) {
        const auto slash = path.find_last_of("/\\");
        const auto split = slash == std::string::npos ? 0 : slash + 1;
        NumberedName pattern;
        if (!parse_numbered_name(path.substr(split), pattern))
            return path;

        const auto directory = path.substr(0, split);
        const auto folder    = std::filesystem::u8path(directory.empty() ? "." : directory);
        std::error_code error;
        bool found    = false;
        uint64_t last = 0;
        if (std::filesystem::is_directory(folder, error)) {
            require_file_access(folder.u8string(), SD_DGL_FILE_READ);
            for (std::filesystem::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
                uint64_t number = 0;
                std::string name;
                try {
                    name = it->path().filename().u8string();
                } catch (const std::system_error&) {
                    continue;
                }
                if (read_number(name, pattern, number) && (!found || number > last)) {
                    found = true;
                    last  = number;
                }
            }
            if (error)
                throw std::runtime_error("cannot list '" + folder.u8string() + "': " + error.message());
        }
        auto number = std::to_string(found ? last + 1 : 0);
        if (number.size() < pattern.width)
            number.insert(0, pattern.width - number.size(), '0');
        return directory + pattern.prefix + number + pattern.suffix;
    }
}
