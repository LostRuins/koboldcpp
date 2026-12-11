#include "api/api.h"
#include "api/metadata.h"

#include <algorithm>
#include <cctype>
#include <codecvt>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <json.hpp>

using json = nlohmann::json;

extern "C" int mz_uncompress(unsigned char* pDest,
                             unsigned long* pDest_len,
                             const unsigned char* pSource,
                             unsigned long source_len);

namespace sd::metadata_reader {
    struct Bytes {
        const uint8_t* bytes;
        size_t length;

        const uint8_t* data() const { return bytes; }
        size_t size() const { return length; }
        const uint8_t* begin() const { return bytes; }
        const uint8_t* end() const { return bytes + length; }
        uint8_t operator[](size_t offset) const { return bytes[offset]; }
    };

    constexpr int MZ_OK        = 0;
    constexpr int MZ_BUF_ERROR = -5;

    // Server uploads reach these parsers, so bound what small inputs can expand into.
    constexpr size_t max_decoded_metadata_bytes = 64 * 1024 * 1024;
    constexpr size_t max_ifd_count              = 64;
    constexpr uint32_t max_exif_array_values    = 4096;

    // Exif tags may share bytes and payloads may repeat, so tags draw on one
    // allowance per file rather than on each payload's size.
    constexpr size_t max_exif_bytes_per_file = 1024 * 1024;

    // Containers can repeat items cheaply (an empty PNG chunk is 12 bytes), so
    // the report size cannot be left to the input size.
    constexpr size_t max_metadata_entries = 65536;

    uint16_t read_u16_be(const Bytes& data, size_t offset) {
        return (static_cast<uint16_t>(data[offset]) << 8) |
               static_cast<uint16_t>(data[offset + 1]);
    }

    uint32_t read_u32_be(const Bytes& data, size_t offset) {
        return (static_cast<uint32_t>(data[offset]) << 24) |
               (static_cast<uint32_t>(data[offset + 1]) << 16) |
               (static_cast<uint32_t>(data[offset + 2]) << 8) |
               static_cast<uint32_t>(data[offset + 3]);
    }

    uint32_t read_u32_le(const Bytes& data, size_t offset) {
        return static_cast<uint32_t>(data[offset]) |
               (static_cast<uint32_t>(data[offset + 1]) << 8) |
               (static_cast<uint32_t>(data[offset + 2]) << 16) |
               (static_cast<uint32_t>(data[offset + 3]) << 24);
    }

    uint16_t read_u16_tiff(const Bytes& data, size_t offset, bool little_endian) {
        if (little_endian) {
            return static_cast<uint16_t>(data[offset]) |
                   (static_cast<uint16_t>(data[offset + 1]) << 8);
        }
        return read_u16_be(data, offset);
    }

    uint32_t read_u32_tiff(const Bytes& data, size_t offset, bool little_endian) {
        if (little_endian) {
            return static_cast<uint32_t>(data[offset]) |
                   (static_cast<uint32_t>(data[offset + 1]) << 8) |
                   (static_cast<uint32_t>(data[offset + 2]) << 16) |
                   (static_cast<uint32_t>(data[offset + 3]) << 24);
        }
        return read_u32_be(data, offset);
    }

    int32_t read_i32_tiff(const Bytes& data, size_t offset, bool little_endian) {
        return static_cast<int32_t>(read_u32_tiff(data, offset, little_endian));
    }

    std::string bytes_to_string(const uint8_t* begin, const uint8_t* end) {
        return std::string(reinterpret_cast<const char*>(begin),
                           reinterpret_cast<const char*>(end));
    }

    std::string trim_trailing_nuls(std::string value) {
        while (!value.empty() && value.back() == '\0') {
            value.pop_back();
        }
        return value;
    }

    std::string hex_preview(const uint8_t* data, size_t size, size_t limit = 64) {
        std::ostringstream oss;
        const size_t count = std::min(size, limit);
        for (size_t i = 0; i < count; ++i) {
            if (i != 0) {
                oss << ' ';
            }
            oss << std::hex << std::setw(2) << std::setfill('0')
                << static_cast<int>(data[i]);
        }
        if (size > limit) {
            oss << " ...";
        }
        return oss.str();
    }

    void push_entry(json& result, json entry) {
        auto& entries = result["entries"];
        if (entries.size() >= max_metadata_entries)
            throw std::runtime_error("metadata entries exceed the limit");
        entries.push_back(std::move(entry));
    }

    std::string marker_name(uint8_t marker) {
        if (marker >= 0xE0 && marker <= 0xEF) {
            return "APP" + std::to_string(marker - 0xE0);
        }
        if (marker == 0xFE) {
            return "COM";
        }
        if (marker == 0xDA) {
            return "SOS";
        }
        if (marker == 0xD8) {
            return "SOI";
        }
        if (marker == 0xD9) {
            return "EOI";
        }
        if (marker >= 0xD0 && marker <= 0xD7) {
            return "RST" + std::to_string(marker - 0xD0);
        }
        std::ostringstream oss;
        oss << "0x" << std::hex << std::uppercase << static_cast<int>(marker);
        return oss.str();
    }

    std::string exif_type_name(uint16_t type) {
        switch (type) {
            case 1:
                return "BYTE";
            case 2:
                return "ASCII";
            case 3:
                return "SHORT";
            case 4:
                return "LONG";
            case 5:
                return "RATIONAL";
            case 7:
                return "UNDEFINED";
            case 9:
                return "SLONG";
            case 10:
                return "SRATIONAL";
            default:
                return "UNKNOWN";
        }
    }

    size_t exif_type_size(uint16_t type) {
        switch (type) {
            case 1:
            case 2:
            case 7:
                return 1;
            case 3:
                return 2;
            case 4:
            case 9:
                return 4;
            case 5:
            case 10:
                return 8;
            default:
                return 0;
        }
    }

    const std::map<uint16_t, const char*>& tiff_tag_names() {
        static const std::map<uint16_t, const char*> names = {
            {0x0100, "ImageWidth"},
            {0x0101, "ImageLength"},
            {0x0102, "BitsPerSample"},
            {0x0103, "Compression"},
            {0x0106, "PhotometricInterpretation"},
            {0x010E, "ImageDescription"},
            {0x010F, "Make"},
            {0x0110, "Model"},
            {0x0111, "StripOffsets"},
            {0x0112, "Orientation"},
            {0x0115, "SamplesPerPixel"},
            {0x011A, "XResolution"},
            {0x011B, "YResolution"},
            {0x0128, "ResolutionUnit"},
            {0x0131, "Software"},
            {0x0132, "DateTime"},
            {0x013B, "Artist"},
            {0x8298, "Copyright"},
            {0x8769, "ExifIFDPointer"},
            {0x8825, "GPSInfoIFDPointer"},
        };
        return names;
    }

    const std::map<uint16_t, const char*>& exif_tag_names() {
        static const std::map<uint16_t, const char*> names = {
            {0x829A, "ExposureTime"},
            {0x829D, "FNumber"},
            {0x8827, "ISOSpeedRatings"},
            {0x9000, "ExifVersion"},
            {0x9003, "DateTimeOriginal"},
            {0x9004, "DateTimeDigitized"},
            {0x9201, "ShutterSpeedValue"},
            {0x9202, "ApertureValue"},
            {0x9204, "ExposureBiasValue"},
            {0x9209, "Flash"},
            {0x920A, "FocalLength"},
            {0x927C, "MakerNote"},
            {0x9286, "UserComment"},
            {0xA001, "ColorSpace"},
            {0xA002, "PixelXDimension"},
            {0xA003, "PixelYDimension"},
            {0xA005, "InteroperabilityIFDPointer"},
            {0xA402, "ExposureMode"},
            {0xA403, "WhiteBalance"},
            {0xA404, "DigitalZoomRatio"},
            {0xA405, "FocalLengthIn35mmFilm"},
            {0xA430, "CameraOwnerName"},
            {0xA431, "BodySerialNumber"},
            {0xA432, "LensSpecification"},
            {0xA433, "LensMake"},
            {0xA434, "LensModel"},
            {0xA435, "LensSerialNumber"},
        };
        return names;
    }

    const std::map<uint16_t, const char*>& gps_tag_names() {
        static const std::map<uint16_t, const char*> names = {
            {0x0000, "GPSVersionID"},
            {0x0001, "GPSLatitudeRef"},
            {0x0002, "GPSLatitude"},
            {0x0003, "GPSLongitudeRef"},
            {0x0004, "GPSLongitude"},
            {0x0005, "GPSAltitudeRef"},
            {0x0006, "GPSAltitude"},
            {0x0007, "GPSTimeStamp"},
            {0x000D, "GPSSpeed"},
            {0x0011, "GPSImgDirection"},
            {0x001D, "GPSDateStamp"},
        };
        return names;
    }

    const std::map<uint16_t, const char*>& interoperability_tag_names() {
        static const std::map<uint16_t, const char*> names = {
            {0x0001, "InteroperabilityIndex"},
            {0x0002, "InteroperabilityVersion"},
            {0x1000, "RelatedImageFileFormat"},
            {0x1001, "RelatedImageWidth"},
            {0x1002, "RelatedImageLength"},
        };
        return names;
    }

    const std::map<uint16_t, const char*>& tag_names_for_ifd(const std::string& ifd_name) {
        if (ifd_name == "Exif") {
            return exif_tag_names();
        }
        if (ifd_name == "GPS") {
            return gps_tag_names();
        }
        if (ifd_name == "Interop") {
            return interoperability_tag_names();
        }
        return tiff_tag_names();
    }

    std::string tag_name_for(uint16_t tag, const std::string& ifd_name) {
        const auto& names = tag_names_for_ifd(ifd_name);
        auto it           = names.find(tag);
        if (it != names.end()) {
            return it->second;
        }

        std::ostringstream oss;
        oss << "0x" << std::hex << std::uppercase << std::setw(4) << std::setfill('0') << tag;
        return oss.str();
    }

    // budget is the decoded byte allowance shared by all chunks of one file.
    bool decompress_zlib(const uint8_t* data,
                         size_t size,
                         std::string& text,
                         std::string& error,
                         size_t& budget) {
        if (size == 0) {
            text.clear();
            return true;
        }
        if (budget == 0) {
            error = "decompressed metadata exceeds the per-file limit";
            return false;
        }

        size_t capacity = std::min(budget, std::max<size_t>(256, size * 4));
        while (true) {
            // Charge every attempt up front: a failed inflation, such as a bad
            // checksum after the full output, still costs its expansion work.
            budget -= capacity;
            std::vector<unsigned char> buffer(capacity);
            unsigned long dest_len = static_cast<unsigned long>(buffer.size());
            int status             = mz_uncompress(buffer.data(),
                                                   &dest_len,
                                                   reinterpret_cast<const unsigned char*>(data),
                                                   static_cast<unsigned long>(size));
            if (status == MZ_OK) {
                text.assign(reinterpret_cast<const char*>(buffer.data()), dest_len);
                budget += capacity - dest_len;
                return true;
            }
            if (status != MZ_BUF_ERROR) {
                std::ostringstream oss;
                oss << "zlib decompression failed with status " << status;
                error = oss.str();
                return false;
            }
            if (budget == 0) {
                error = "decompressed metadata exceeds the per-file limit";
                return false;
            }
            capacity = std::min(budget, capacity * 2);
        }
    }

    void append_raw_preview(json& entry, const uint8_t* data, size_t size, bool include_raw) {
        if (include_raw) {
            entry["raw_hex_preview"] = hex_preview(data, size);
        }
    }

    json parse_ifd(const Bytes& data,
                   size_t tiff_start,
                   uint32_t offset,
                   bool little_endian,
                   const std::string& ifd_name,
                   bool include_raw,
                   std::set<uint32_t>& visited,
                   size_t& value_budget,
                   std::string& warning);

    json parse_exif_tiff(const uint8_t* payload,
                         size_t size,
                         bool include_raw,
                         size_t& budget,
                         std::string& error);

    bool parse_png(const Bytes& data,
                   bool include_raw,
                   json& result,
                   std::string& error);

    bool parse_jpeg(const Bytes& data,
                    bool include_raw,
                    json& result,
                    std::string& error);

    bool parse_webp(const Bytes& data,
                    bool include_raw,
                    json& result,
                    std::string& error);

    json parse_exif_user_comment(const uint8_t* data, size_t size) {
        if (size >= 8 && memcmp(data, "ASCII\0\0\0", 8) == 0) {
            return trim_trailing_nuls(bytes_to_string(data + 8, data + size));
        }
        if (size < 8 || memcmp(data, "UNICODE\0", 8) != 0) {
            return json{{"raw_hex_preview", hex_preview(data, size)}};
        }
        size_t offset = 8;
        // WebUI's piexif writer uses big-endian UTF-16 without a BOM.
        bool little_endian = false;
        if (size >= 10 && ((data[8] == 0xfe && data[9] == 0xff) || (data[8] == 0xff && data[9] == 0xfe))) {
            little_endian = data[8] == 0xff;
            offset        = 10;
        }
        if ((size - offset) % 2 != 0) {
            return json{{"error", "truncated UTF-16 UserComment"}, {"raw_hex_preview", hex_preview(data, size)}};
        }
        std::u16string text;
        for (; offset < size; offset += 2) {
            text.push_back(static_cast<char16_t>(little_endian ? data[offset] | (uint16_t(data[offset + 1]) << 8)
                                                               : (uint16_t(data[offset]) << 8) | data[offset + 1]));
        }
        try {
            std::wstring_convert<std::codecvt_utf8_utf16<char16_t>, char16_t> converter;
            return trim_trailing_nuls(converter.to_bytes(text));
        } catch (const std::range_error&) {
            return json{{"error", "invalid UTF-16 UserComment"}, {"raw_hex_preview", hex_preview(data, size)}};
        }
    }

    json parse_exif_value(const Bytes& data,
                          size_t value_offset,
                          uint16_t tag,
                          uint16_t type,
                          uint32_t count,
                          bool little_endian,
                          bool include_raw,
                          const uint8_t* raw_ptr,
                          size_t raw_size) {
        json value;
        switch (type) {
            case 1: {
                if (count == 1) {
                    value = data[value_offset];
                } else {
                    json arr = json::array();
                    for (uint32_t i = 0; i < count; ++i) {
                        arr.push_back(data[value_offset + i]);
                    }
                    value = std::move(arr);
                }
                break;
            }
            case 2:
                value = trim_trailing_nuls(bytes_to_string(data.data() + value_offset,
                                                           data.data() + value_offset + count));
                break;
            case 3: {
                if (count == 1) {
                    value = read_u16_tiff(data, value_offset, little_endian);
                } else {
                    json arr = json::array();
                    for (uint32_t i = 0; i < count; ++i) {
                        arr.push_back(read_u16_tiff(data, value_offset + i * 2, little_endian));
                    }
                    value = std::move(arr);
                }
                break;
            }
            case 4: {
                if (count == 1) {
                    value = read_u32_tiff(data, value_offset, little_endian);
                } else {
                    json arr = json::array();
                    for (uint32_t i = 0; i < count; ++i) {
                        arr.push_back(read_u32_tiff(data, value_offset + i * 4, little_endian));
                    }
                    value = std::move(arr);
                }
                break;
            }
            case 5: {
                auto read_rational = [&](size_t off) {
                    uint32_t num = read_u32_tiff(data, off, little_endian);
                    uint32_t den = read_u32_tiff(data, off + 4, little_endian);
                    std::ostringstream oss;
                    oss << num << "/" << den;
                    if (den != 0) {
                        oss << " (" << std::fixed << std::setprecision(6)
                            << static_cast<double>(num) / static_cast<double>(den) << ")";
                    }
                    return oss.str();
                };

                if (count == 1) {
                    value = read_rational(value_offset);
                } else {
                    json arr = json::array();
                    for (uint32_t i = 0; i < count; ++i) {
                        arr.push_back(read_rational(value_offset + i * 8));
                    }
                    value = std::move(arr);
                }
                break;
            }
            case 7:
                value = tag == 0x9286 ? parse_exif_user_comment(data.data() + value_offset, count)
                                      : json(bytes_to_string(data.data() + value_offset,
                                                             data.data() + value_offset + count));
                break;
            case 9: {
                if (count == 1) {
                    value = read_i32_tiff(data, value_offset, little_endian);
                } else {
                    json arr = json::array();
                    for (uint32_t i = 0; i < count; ++i) {
                        arr.push_back(read_i32_tiff(data, value_offset + i * 4, little_endian));
                    }
                    value = std::move(arr);
                }
                break;
            }
            case 10: {
                auto read_srational = [&](size_t off) {
                    int32_t num = read_i32_tiff(data, off, little_endian);
                    int32_t den = read_i32_tiff(data, off + 4, little_endian);
                    std::ostringstream oss;
                    oss << num << "/" << den;
                    if (den != 0) {
                        oss << " (" << std::fixed << std::setprecision(6)
                            << static_cast<double>(num) / static_cast<double>(den) << ")";
                    }
                    return oss.str();
                };

                if (count == 1) {
                    value = read_srational(value_offset);
                } else {
                    json arr = json::array();
                    for (uint32_t i = 0; i < count; ++i) {
                        arr.push_back(read_srational(value_offset + i * 8));
                    }
                    value = std::move(arr);
                }
                break;
            }
            default:
                value = nullptr;
                break;
        }

        if (include_raw && raw_ptr != nullptr && raw_size != 0) {
            return json{
                {"decoded", value},
                {"raw_hex_preview", hex_preview(raw_ptr, raw_size)},
            };
        }

        return value;
    }

    json parse_ifd(const Bytes& data,
                   size_t tiff_start,
                   uint32_t offset,
                   bool little_endian,
                   const std::string& ifd_name,
                   bool include_raw,
                   std::set<uint32_t>& visited,
                   size_t& value_budget,
                   std::string& warning) {
        if (offset == 0) {
            return nullptr;
        }
        if (visited.size() >= max_ifd_count) {
            warning = "too many IFDs";
            return nullptr;
        }
        if (!visited.insert(offset).second) {
            warning = "detected recursive IFD pointer";
            return nullptr;
        }
        if (tiff_start + offset + 2 > data.size()) {
            warning = "IFD offset out of range";
            return nullptr;
        }

        const size_t ifd_offset = tiff_start + offset;
        const uint16_t count    = read_u16_tiff(data, ifd_offset, little_endian);
        if (ifd_offset + 2 + static_cast<size_t>(count) * 12 + 4 > data.size()) {
            warning = "IFD entries exceed Exif payload size";
            return nullptr;
        }

        json ifd;
        ifd["name"] = ifd_name;
        ifd["tags"] = json::array();

        std::vector<std::pair<std::string, uint32_t>> subifds;

        for (uint16_t i = 0; i < count; ++i) {
            // Entries share the payload-sized budget with values, so overlapping
            // tables cannot emit more entries than the payload could hold.
            if (value_budget < 12) {
                warning = "Exif entries exceed the decoding limit";
                break;
            }
            value_budget -= 12;
            const size_t entry_offset    = ifd_offset + 2 + static_cast<size_t>(i) * 12;
            const uint16_t tag           = read_u16_tiff(data, entry_offset, little_endian);
            const uint16_t type          = read_u16_tiff(data, entry_offset + 2, little_endian);
            const uint32_t value_count   = read_u32_tiff(data, entry_offset + 4, little_endian);
            const uint32_t value_pointer = read_u32_tiff(data, entry_offset + 8, little_endian);

            json tag_json;
            tag_json["id"]    = tag;
            tag_json["name"]  = tag_name_for(tag, ifd_name);
            tag_json["type"]  = exif_type_name(type);
            tag_json["count"] = value_count;

            const size_t unit_size = exif_type_size(type);
            if (unit_size == 0) {
                tag_json["error"] = "unsupported Exif type";
                ifd["tags"].push_back(tag_json);
                continue;
            }

            const size_t total_size = unit_size * static_cast<size_t>(value_count);
            size_t value_offset     = 0;
            const uint8_t* raw_ptr  = nullptr;
            if (total_size <= 4) {
                value_offset = entry_offset + 8;
                raw_ptr      = data.data() + value_offset;
            } else {
                if (tiff_start + value_pointer + total_size > data.size()) {
                    tag_json["error"] = "Exif value points outside payload";
                    ifd["tags"].push_back(tag_json);
                    continue;
                }
                value_offset = tiff_start + value_pointer;
                raw_ptr      = data.data() + value_offset;
            }
            const size_t external_size = total_size <= 4 ? 0 : total_size;
            if (external_size > value_budget || (type != 2 && type != 7 && value_count > max_exif_array_values)) {
                tag_json["error"] = "Exif value exceeds the decoding limit";
                ifd["tags"].push_back(tag_json);
                continue;
            }
            value_budget -= external_size;

            tag_json["value"] = parse_exif_value(data,
                                                 value_offset,
                                                 tag,
                                                 type,
                                                 value_count,
                                                 little_endian,
                                                 include_raw,
                                                 raw_ptr,
                                                 total_size);
            ifd["tags"].push_back(tag_json);

            if ((tag == 0x8769 && (ifd_name == "IFD0" || ifd_name == "IFD1"))) {
                subifds.push_back({"Exif", value_pointer});
            } else if ((tag == 0x8825 && (ifd_name == "IFD0" || ifd_name == "IFD1"))) {
                subifds.push_back({"GPS", value_pointer});
            } else if (tag == 0xA005 && ifd_name == "Exif") {
                subifds.push_back({"Interop", value_pointer});
            }
        }

        const uint32_t next_ifd_offset =
            read_u32_tiff(data, ifd_offset + 2 + static_cast<size_t>(count) * 12, little_endian);

        json children = json::array();
        for (const auto& [child_name, child_offset] : subifds) {
            json child = parse_ifd(data,
                                   tiff_start,
                                   child_offset,
                                   little_endian,
                                   child_name,
                                   include_raw,
                                   visited,
                                   value_budget,
                                   warning);
            if (!child.is_null()) {
                children.push_back(child);
            }
        }
        if (!children.empty()) {
            ifd["children"] = std::move(children);
        }

        if (next_ifd_offset != 0 && (ifd_name == "IFD0" || ifd_name == "IFD1")) {
            json next_ifd = parse_ifd(data,
                                      tiff_start,
                                      next_ifd_offset,
                                      little_endian,
                                      "IFD1",
                                      include_raw,
                                      visited,
                                      value_budget,
                                      warning);
            if (!next_ifd.is_null()) {
                ifd["next_ifd"] = std::move(next_ifd);
            }
        }

        return ifd;
    }

    json parse_exif_tiff(const uint8_t* payload,
                         size_t size,
                         bool include_raw,
                         size_t& budget,
                         std::string& error) {
        const Bytes data{payload, size};
        json result;

        if (data.size() < 8) {
            error = "Exif payload too small";
            return result;
        }

        bool little_endian = false;
        if (data[0] == 'I' && data[1] == 'I') {
            little_endian = true;
        } else if (data[0] == 'M' && data[1] == 'M') {
            little_endian = false;
        } else {
            error = "invalid TIFF byte order";
            return result;
        }

        const uint16_t magic = read_u16_tiff(data, 2, little_endian);
        if (magic != 42) {
            std::ostringstream oss;
            oss << "unsupported TIFF magic " << magic;
            error = oss.str();
            return result;
        }

        std::set<uint32_t> visited;
        std::string warning;
        json ifd0 = parse_ifd(data,
                              0,
                              read_u32_tiff(data, 4, little_endian),
                              little_endian,
                              "IFD0",
                              include_raw,
                              visited,
                              budget,
                              warning);

        result["byte_order"] = little_endian ? "little_endian" : "big_endian";
        result["ifds"]       = json::array();
        if (!ifd0.is_null()) {
            result["ifds"].push_back(ifd0);
        }
        if (!warning.empty()) {
            result["warning"] = warning;
        }
        return result;
    }

    bool parse_png(const Bytes& data,
                   bool include_raw,
                   json& result,
                   std::string& error) {
        static constexpr uint8_t sig[] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
        if (data.size() < sizeof(sig) ||
            !std::equal(std::begin(sig), std::end(sig), data.begin())) {
            error = "not a PNG file";
            return false;
        }

        result["format"]  = "PNG";
        result["entries"] = json::array();

        size_t decoded_budget = max_decoded_metadata_bytes;
        size_t exif_budget    = max_exif_bytes_per_file;

        size_t offset = sizeof(sig);
        while (offset + 12 <= data.size()) {
            const uint32_t length = read_u32_be(data, offset);
            const std::string type =
                bytes_to_string(data.data() + offset + 4, data.data() + offset + 8);
            offset += 8;

            if (offset + static_cast<size_t>(length) + 4 > data.size()) {
                error = "PNG chunk exceeds file size";
                return false;
            }

            const uint8_t* payload = data.data() + offset;
            const uint32_t crc     = read_u32_be(data, offset + length);

            json entry;
            entry["entry_type"] = "chunk";
            entry["name"]       = type;
            entry["length"]     = length;
            entry["crc"]        = crc;
            entry["critical"]   = !type.empty() && std::isupper(static_cast<unsigned char>(type[0])) != 0;
            entry["metadata_like"] =
                !(type == "IHDR" || type == "PLTE" || type == "IDAT" || type == "IEND");

            if (type == "IHDR" && length == 13) {
                entry["data"] = json{
                    {"width", read_u32_be(data, offset)},
                    {"height", read_u32_be(data, offset + 4)},
                    {"bit_depth", payload[8]},
                    {"color_type", payload[9]},
                    {"compression_method", payload[10]},
                    {"filter_method", payload[11]},
                    {"interlace_method", payload[12]},
                };
            } else if (type == "tEXt") {
                const uint8_t* separator =
                    static_cast<const uint8_t*>(memchr(payload, '\0', length));
                if (separator != nullptr) {
                    entry["data"] = json{
                        {"keyword", bytes_to_string(payload, separator)},
                        {"text", bytes_to_string(separator + 1, payload + length)},
                    };
                }
            } else if (type == "zTXt") {
                const uint8_t* separator =
                    static_cast<const uint8_t*>(memchr(payload, '\0', length));
                if (separator != nullptr && separator + 2 <= payload + length) {
                    json meta;
                    meta["keyword"]            = bytes_to_string(payload, separator);
                    meta["compression_method"] = separator[1];
                    std::string text;
                    std::string decompress_error;
                    if (decompress_zlib(separator + 2,
                                        static_cast<size_t>(payload + length - (separator + 2)),
                                        text,
                                        decompress_error,
                                        decoded_budget)) {
                        meta["text"] = text;
                    } else {
                        meta["decompression_error"] = decompress_error;
                    }
                    entry["data"] = std::move(meta);
                }
            } else if (type == "iTXt") {
                const uint8_t* keyword_end =
                    static_cast<const uint8_t*>(memchr(payload, '\0', length));
                if (keyword_end != nullptr && keyword_end + 3 <= payload + length) {
                    json meta;
                    meta["keyword"] = bytes_to_string(payload, keyword_end);

                    const uint8_t compression_flag   = keyword_end[1];
                    const uint8_t compression_method = keyword_end[2];
                    const uint8_t* cursor            = keyword_end + 3;

                    const uint8_t* language_end =
                        static_cast<const uint8_t*>(memchr(cursor, '\0', payload + length - cursor));
                    if (language_end == nullptr) {
                        language_end = payload + length;
                    }
                    meta["language_tag"] = bytes_to_string(cursor, language_end);
                    cursor               = std::min(language_end + 1, payload + length);

                    const uint8_t* translated_end =
                        static_cast<const uint8_t*>(memchr(cursor, '\0', payload + length - cursor));
                    if (translated_end == nullptr) {
                        translated_end = payload + length;
                    }
                    meta["translated_keyword"] = bytes_to_string(cursor, translated_end);
                    cursor                     = std::min(translated_end + 1, payload + length);

                    meta["compression_flag"]   = compression_flag;
                    meta["compression_method"] = compression_method;

                    std::string text;
                    std::string decompress_error;
                    if (compression_flag == 1) {
                        if (decompress_zlib(cursor,
                                            static_cast<size_t>(payload + length - cursor),
                                            text,
                                            decompress_error,
                                            decoded_budget)) {
                            meta["text"] = text;
                        } else {
                            meta["decompression_error"] = decompress_error;
                        }
                    } else {
                        meta["text"] = bytes_to_string(cursor, payload + length);
                    }
                    entry["data"] = std::move(meta);
                }
            } else if (type == "eXIf") {
                std::string exif_error;
                json meta = parse_exif_tiff(payload, length, include_raw, exif_budget, exif_error);
                if (!meta.empty()) {
                    entry["data"] = std::move(meta);
                }
                if (!exif_error.empty()) {
                    entry["error"] = exif_error;
                }
            } else if (type == "iCCP") {
                const uint8_t* separator =
                    static_cast<const uint8_t*>(memchr(payload, '\0', length));
                if (separator != nullptr && separator + 2 <= payload + length) {
                    json meta;
                    meta["profile_name"]       = bytes_to_string(payload, separator);
                    meta["compression_method"] = separator[1];
                    std::string profile;
                    std::string decompress_error;
                    if (decompress_zlib(separator + 2,
                                        static_cast<size_t>(payload + length - (separator + 2)),
                                        profile,
                                        decompress_error,
                                        decoded_budget)) {
                        meta["profile_size"] = profile.size();
                        if (include_raw) {
                            meta["profile_hex_preview"] =
                                hex_preview(reinterpret_cast<const uint8_t*>(profile.data()), profile.size());
                        }
                    } else {
                        meta["decompression_error"] = decompress_error;
                    }
                    entry["data"] = std::move(meta);
                }
            } else if (type == "gAMA" && length == 4) {
                entry["data"] = json{{"gamma_times_100000", read_u32_be(data, offset)}};
            } else if (type == "cHRM" && length == 32) {
                entry["data"] = json{
                    {"white_point_x", read_u32_be(data, offset)},
                    {"white_point_y", read_u32_be(data, offset + 4)},
                    {"red_x", read_u32_be(data, offset + 8)},
                    {"red_y", read_u32_be(data, offset + 12)},
                    {"green_x", read_u32_be(data, offset + 16)},
                    {"green_y", read_u32_be(data, offset + 20)},
                    {"blue_x", read_u32_be(data, offset + 24)},
                    {"blue_y", read_u32_be(data, offset + 28)},
                };
            } else if (type == "sRGB" && length == 1) {
                entry["data"] = json{{"rendering_intent", payload[0]}};
            } else if (type == "pHYs" && length == 9) {
                entry["data"] = json{
                    {"pixels_per_unit_x", read_u32_be(data, offset)},
                    {"pixels_per_unit_y", read_u32_be(data, offset + 4)},
                    {"unit_specifier", payload[8]},
                };
            } else if (type == "tIME" && length == 7) {
                entry["data"] = json{
                    {"year", read_u16_be(data, offset)},
                    {"month", payload[2]},
                    {"day", payload[3]},
                    {"hour", payload[4]},
                    {"minute", payload[5]},
                    {"second", payload[6]},
                };
            } else {
                append_raw_preview(entry, payload, length, include_raw);
            }

            push_entry(result, entry);
            offset += static_cast<size_t>(length) + 4;

            if (type == "IEND") {
                return true;
            }
        }

        error = "PNG missing IEND chunk";
        return false;
    }

    bool parse_jpeg(const Bytes& data,
                    bool include_raw,
                    json& result,
                    std::string& error) {
        if (data.size() < 2 || data[0] != 0xFF || data[1] != 0xD8) {
            error = "not a JPEG file";
            return false;
        }

        result["format"]  = "JPEG";
        result["entries"] = json::array();

        size_t exif_budget = max_exif_bytes_per_file;

        size_t offset = 2;
        while (offset + 1 < data.size()) {
            if (data[offset] != 0xFF) {
                error = "invalid JPEG marker alignment";
                return false;
            }

            while (offset < data.size() && data[offset] == 0xFF) {
                ++offset;
            }
            if (offset >= data.size()) {
                break;
            }

            const uint8_t marker = data[offset++];
            if (marker == 0xD9 || marker == 0xDA) {
                break;
            }
            if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
                continue;
            }
            if (offset + 2 > data.size()) {
                error = "JPEG marker missing segment length";
                return false;
            }

            const uint16_t segment_length = read_u16_be(data, offset);
            if (segment_length < 2 || offset + segment_length > data.size()) {
                error = "JPEG segment exceeds file size";
                return false;
            }
            offset += 2;

            const uint8_t* payload    = data.data() + offset;
            const size_t payload_size = segment_length - 2;
            json entry;
            entry["entry_type"] = "segment";
            entry["marker"]     = marker_name(marker);
            entry["length"]     = payload_size;
            entry["metadata_like"] =
                (marker == 0xFE) || (marker >= 0xE0 && marker <= 0xEF);

            if (marker == 0xFE) {
                std::string comment  = bytes_to_string(payload, payload + payload_size);
                const auto separator = comment.find('\0');
                const auto label     = comment.substr(0, separator);
                if (separator != std::string::npos && (label == "parameters" || label == "dgl")) {
                    entry["data"] = json{
                        {"label", label},
                        {"text", trim_trailing_nuls(comment.substr(separator + 1))},
                    };
                } else {
                    entry["data"] = json{{"text", trim_trailing_nuls(comment)}};
                }
            } else if (marker == 0xE0 && payload_size >= 5 &&
                       memcmp(payload, "JFIF\0", 5) == 0) {
                entry["data"] = json{
                    {"identifier", "JFIF"},
                    {"version_major", payload_size >= 7 ? payload[5] : 0},
                    {"version_minor", payload_size >= 7 ? payload[6] : 0},
                    {"density_units", payload_size >= 8 ? payload[7] : 0},
                    {"x_density", payload_size >= 10 ? read_u16_be(data, offset + 8) : 0},
                    {"y_density", payload_size >= 12 ? read_u16_be(data, offset + 10) : 0},
                };
            } else if (marker == 0xE1 && payload_size >= 6 &&
                       memcmp(payload, "Exif\0\0", 6) == 0) {
                std::string exif_error;
                json meta = parse_exif_tiff(payload + 6, payload_size - 6, include_raw, exif_budget, exif_error);
                if (!meta.empty()) {
                    entry["data"] = std::move(meta);
                }
                if (!exif_error.empty()) {
                    entry["error"] = exif_error;
                }
            } else if (marker == 0xE1 && payload_size >= 29 &&
                       memcmp(payload, "http://ns.adobe.com/xap/1.0/\0", 29) == 0) {
                entry["data"] = json{
                    {"type", "XMP"},
                    {"xml", bytes_to_string(payload + 29, payload + payload_size)},
                };
            } else if (marker == 0xE2 && payload_size >= 14 &&
                       memcmp(payload, "ICC_PROFILE\0", 12) == 0) {
                json meta;
                meta["type"]           = "ICC_PROFILE";
                meta["sequence_no"]    = payload[12];
                meta["sequence_count"] = payload[13];
                meta["profile_size"]   = payload_size - 14;
                if (include_raw && payload_size > 14) {
                    meta["profile_hex_preview"] = hex_preview(payload + 14, payload_size - 14);
                }
                entry["data"] = std::move(meta);
            } else if (marker == 0xEE && payload_size >= 12 &&
                       memcmp(payload, "Adobe\0", 6) == 0) {
                entry["data"] = json{
                    {"identifier", "Adobe"},
                    {"version", read_u16_be(data, offset + 6)},
                    {"flags0", read_u16_be(data, offset + 8)},
                    {"flags1", read_u16_be(data, offset + 10)},
                    {"color_transform", payload[11]},
                };
            } else {
                append_raw_preview(entry, payload, payload_size, include_raw);
            }

            push_entry(result, entry);
            offset += payload_size;
        }

        return true;
    }

    bool parse_webp(const Bytes& data,
                    bool include_raw,
                    json& result,
                    std::string& error) {
        if (data.size() < 12 ||
            memcmp(data.data(), "RIFF", 4) != 0 ||
            memcmp(data.data() + 8, "WEBP", 4) != 0) {
            error = "not a WebP file";
            return false;
        }

        result["format"]  = "WEBP";
        result["entries"] = json::array();

        size_t exif_budget = max_exif_bytes_per_file;

        size_t offset = 12;
        while (offset + 8 <= data.size()) {
            const std::string raw_type =
                bytes_to_string(data.data() + offset, data.data() + offset + 4);
            const uint32_t length = read_u32_le(data, offset + 4);
            offset += 8;

            if (offset + static_cast<size_t>(length) > data.size()) {
                error = "WebP chunk exceeds file size";
                return false;
            }

            const uint8_t* payload = data.data() + offset;
            const std::string type =
                !raw_type.empty() && raw_type.back() == ' '
                    ? raw_type.substr(0, raw_type.size() - 1)
                    : raw_type;

            json entry;
            entry["entry_type"] = "chunk";
            entry["name"]       = type;
            entry["length"]     = length;
            entry["metadata_like"] =
                (raw_type == "ICCP" || raw_type == "EXIF" || raw_type == "XMP ");

            if (raw_type == "VP8X" && length >= 10) {
                entry["data"] = json{
                    {"icc_profile", (payload[0] & 0x20) != 0},
                    {"alpha", (payload[0] & 0x10) != 0},
                    {"exif", (payload[0] & 0x08) != 0},
                    {"xmp", (payload[0] & 0x04) != 0},
                    {"animation", (payload[0] & 0x02) != 0},
                    {"canvas_width", 1 + static_cast<uint32_t>(payload[4]) + (static_cast<uint32_t>(payload[5]) << 8) + (static_cast<uint32_t>(payload[6]) << 16)},
                    {"canvas_height", 1 + static_cast<uint32_t>(payload[7]) + (static_cast<uint32_t>(payload[8]) << 8) + (static_cast<uint32_t>(payload[9]) << 16)},
                };
            } else if (raw_type == "EXIF") {
                std::string exif_error;
                json meta = parse_exif_tiff(payload, length, include_raw, exif_budget, exif_error);
                if (!meta.empty()) {
                    entry["data"] = std::move(meta);
                }
                if (!exif_error.empty()) {
                    entry["error"] = exif_error;
                }
            } else if (raw_type == "XMP ") {
                entry["data"] = json{
                    {"type", "XMP"},
                    {"xml", trim_trailing_nuls(bytes_to_string(payload, payload + length))},
                };
            } else if (raw_type == "ICCP") {
                entry["data"] = json{{"profile_size", length}};
                append_raw_preview(entry["data"], payload, length, include_raw);
            } else {
                append_raw_preview(entry, payload, length, include_raw);
            }

            push_entry(result, entry);
            offset += static_cast<size_t>(length) + (length & 1u);
        }

        return true;
    }

    static bool parse_avi_chunks(const Bytes& data, size_t offset, size_t end, bool info, bool include_raw, json& result, std::string& error) {
        while (offset < end) {
            if (end - offset < 8) {
                error = "truncated AVI chunk header";
                return false;
            }
            const auto name   = bytes_to_string(data.data() + offset, data.data() + offset + 4);
            const size_t size = read_u32_le(data, offset + 4);
            offset += 8;
            if (size > end - offset || (size & 1u) > end - offset - size) {
                error = "AVI chunk exceeds its container";
                return false;
            }
            json entry = {{"entry_type", "chunk"}, {"name", name}, {"length", size}, {"metadata_like", info}};
            if (name == "LIST") {
                if (size < 4) {
                    error = "truncated AVI LIST type";
                    return false;
                }
                const auto type            = bytes_to_string(data.data() + offset, data.data() + offset + 4);
                entry["data"]["list_type"] = type;
                if (type == "INFO" && !info &&
                    !parse_avi_chunks(data, offset + 4, offset + size, true, include_raw, result, error))
                    return false;
            } else if (info) {
                entry["data"]["text"] = trim_trailing_nuls(bytes_to_string(data.data() + offset, data.data() + offset + size));
            } else {
                append_raw_preview(entry, data.data() + offset, size, include_raw);
            }
            push_entry(result, std::move(entry));
            offset += size + (size & 1u);
        }
        return true;
    }

    static bool parse_avi(const Bytes& data, bool include_raw, json& result, std::string& error) {
        result        = {{"format", "AVI"}, {"entries", json::array()}};
        size_t offset = 0;
        while (offset < data.size()) {
            if (data.size() - offset < 12 || memcmp(data.data() + offset, "RIFF", 4) != 0 ||
                memcmp(data.data() + offset + 8, offset == 0 ? "AVI " : "AVIX", 4) != 0) {
                error = "invalid AVI RIFF header";
                return false;
            }
            const size_t size = read_u32_le(data, offset + 4);
            if (size < 4 || size > data.size() - offset - 8 ||
                (size & 1u) > data.size() - offset - 8 - size) {
                error = "AVI RIFF size exceeds file size";
                return false;
            }
            if (!parse_avi_chunks(data, offset + 12, offset + 8 + size, false, include_raw, result, error))
                return false;
            offset += 8 + size + (size & 1u);
        }
        return true;
    }

    static bool read_ebml_uint(const Bytes& data, size_t& offset, size_t end, bool id, uint64_t& value, bool& unknown) {
        if (offset == end || data[offset] == 0)
            return false;
        uint8_t mask  = 0x80;
        size_t length = 1;
        while (!(data[offset] & mask)) {
            mask >>= 1;
            ++length;
        }
        if (length > (id ? 4u : 8u) || length > end - offset)
            return false;
        value = data[offset++] & (id ? 0xff : mask - 1);
        for (size_t i = 1; i < length; ++i)
            value = (value << 8) | data[offset++];
        unknown = !id && value == (uint64_t(1) << (7 * length)) - 1;
        return true;
    }

    static bool is_webm_segment_child(uint64_t id) {
        return id == 0x114D9B74 || id == 0x1549A966 || id == 0x1654AE6B ||
               id == 0x1F43B675 || id == 0x1C53BB6B || id == 0x1941A469 ||
               id == 0x1043A770 || id == 0x1254C367;
    }

    static bool parse_webm_elements(const Bytes& data, size_t& offset, size_t end, uint64_t parent, bool unknown_cluster, int depth, bool include_raw, json& result, std::string& error) {
        if (depth > 16) {
            error = "WebM tag nesting exceeds limit";
            return false;
        }
        std::string tag_name;
        std::string tag_text;
        bool has_text = false;
        while (offset < end) {
            const auto start = offset;
            uint64_t id, size;
            bool unknown;
            if (!read_ebml_uint(data, offset, end, true, id, unknown)) {
                error = "invalid or truncated WebM element ID";
                return false;
            }
            // An unknown-size Cluster ends at the next Segment-level element.
            if (unknown_cluster && is_webm_segment_child(id)) {
                offset = start;
                return true;
            }
            if (!read_ebml_uint(data, offset, end, false, size, unknown) ||
                (!unknown && size > end - offset)) {
                error = "invalid or truncated WebM element size";
                return false;
            }
            if (unknown && id != 0x18538067 && id != 0x1F43B675) {
                error = "unsupported unknown-size WebM element";
                return false;
            }
            const size_t stop    = unknown ? end : offset + static_cast<size_t>(size);
            const bool container = (parent == 0 && (id == 0x1A45DFA3 || id == 0x18538067)) ||
                                   (parent == 0x18538067 && (id == 0x1254C367 || (id == 0x1F43B675 && unknown))) ||
                                   (parent == 0x1254C367 && id == 0x7373) ||
                                   ((parent == 0x7373 || parent == 0x67C8) && id == 0x67C8);
            if (parent == 0 && id == 0x18538067)
                result["has_segment"] = true;
            if (parent == 0x1A45DFA3 && id == 0x4282) {
                const auto type = bytes_to_string(data.data() + offset, data.data() + stop);
                if (type != "webm" && type != "matroska") {
                    error = "EBML document is not WebM or Matroska";
                    return false;
                }
                result["doc_type"] = type;
                result["format"]   = type == "webm" ? "WEBM" : "MATROSKA";
            }
            if (parent == 0x67C8 && (id == 0x45A3 || id == 0x4487)) {
                auto value = bytes_to_string(data.data() + offset, data.data() + stop);
                if (id == 0x45A3)
                    tag_name = std::move(value);
                else {
                    tag_text = std::move(value);
                    has_text = true;
                }
            }
            if (parent == 0 || parent == 0x18538067) {
                std::ostringstream name;
                name << "0x" << std::hex << std::uppercase << id;
                json entry = {{"entry_type", "element"}, {"name", name.str()}, {"length", stop - offset}, {"metadata_like", false}};
                if (unknown)
                    entry["unknown_size"] = true;
                append_raw_preview(entry, data.data() + offset, stop - offset, include_raw);
                push_entry(result, std::move(entry));
            }
            if (container) {
                if (!parse_webm_elements(data, offset, stop, id, id == 0x1F43B675 && unknown,
                                         depth + 1, include_raw, result, error))
                    return false;
            } else {
                offset = stop;
            }
        }
        if (parent == 0x67C8 && has_text) {
            push_entry(result, {{"entry_type", "tag"}, {"name", tag_name}, {"metadata_like", true}, {"data", {{"text", tag_text}}}});
        }
        return true;
    }

    static bool parse_webm(const Bytes& data, bool include_raw, json& result, std::string& error) {
        result        = {{"format", "WEBM"}, {"entries", json::array()}};
        size_t offset = 0;
        if (!parse_webm_elements(data, offset, data.size(), 0, false, 0, include_raw, result, error))
            return false;
        if (!result.contains("doc_type") || !result.value("has_segment", false)) {
            error = "missing WebM document type or Segment";
            return false;
        }
        result.erase("has_segment");
        return true;
    }

    static std::string mp4_box_name(const uint8_t* type) {
        // iTunes item names such as (c)cmt start with the Latin-1 copyright sign.
        return type[0] == 0xA9 ? "\xC2\xA9" + bytes_to_string(type + 1, type + 4) : bytes_to_string(type, type + 4);
    }

    // QuickTime metadata lists its names in a keys box; ilst items refer to
    // them by 1-based index in place of an item type.
    // Each ilst item copies the name of the key it refers to, so a long name
    // would multiply across items. Real keys are short reverse-DNS names.
    constexpr size_t max_mp4_key_bytes = 256;

    static bool parse_mp4_keys(const Bytes& data, size_t offset, size_t end, std::vector<std::string>& keys) {
        if (end - offset < 8)
            return false;
        const uint32_t count = read_u32_be(data, offset + 4);
        offset += 8;
        for (uint32_t i = 0; i < count; ++i) {
            const size_t size = end - offset >= 8 ? read_u32_be(data, offset) : 0;
            if (size < 8 || size > end - offset)
                return false;
            // An empty name keeps later indices aligned; items that use it keep their raw type.
            keys.push_back(size - 8 <= max_mp4_key_bytes ? bytes_to_string(data.data() + offset + 8, data.data() + offset + size) : std::string());
            offset += size;
        }
        return true;
    }

    static bool parse_mp4_boxes(const Bytes& data, size_t offset, size_t end, const std::string& parent, int depth, bool include_raw, json& result, std::string& error, std::vector<std::string>* keys = nullptr) {
        if (depth > 16) {
            error = "MP4 box nesting exceeds limit";
            return false;
        }
        while (offset < end) {
            if (end - offset < 8) {
                error = "truncated MP4 box header";
                return false;
            }
            uint64_t size      = read_u32_be(data, offset);
            auto name          = mp4_box_name(data.data() + offset + 4);
            if (parent == "ilst" && keys) {
                const uint32_t index = read_u32_be(data, offset + 4);
                if (index >= 1 && index <= keys->size() && !(*keys)[index - 1].empty())
                    name = (*keys)[index - 1];
            }
            size_t header_size = 8;
            if (size == 1) {
                if (end - offset < 16) {
                    error = "truncated MP4 box header";
                    return false;
                }
                size        = (uint64_t(read_u32_be(data, offset + 8)) << 32) | read_u32_be(data, offset + 12);
                header_size = 16;
            } else if (size == 0) {
                size = end - offset;
            }
            if (size < header_size || size > end - offset) {
                error = "MP4 box exceeds its container";
                return false;
            }
            const size_t payload = offset + header_size;
            const size_t stop    = offset + static_cast<size_t>(size);
            if (parent.empty()) {
                json entry = {{"entry_type", "box"}, {"name", name}, {"length", stop - payload}, {"metadata_like", false}};
                append_raw_preview(entry, data.data() + payload, std::min<size_t>(stop - payload, 64), include_raw);
                push_entry(result, std::move(entry));
            }
            bool ok = true;
            if ((parent.empty() && name == "moov") || (parent == "moov" && name == "udta") || (parent == "meta" && name == "ilst")) {
                ok = parse_mp4_boxes(data, payload, stop, name, depth + 1, include_raw, result, error, keys);
            } else if (parent == "meta" && name == "keys") {
                ok = keys && parse_mp4_keys(data, payload, stop, *keys);
                if (!ok)
                    error = "invalid MP4 metadata keys";
            } else if ((parent == "moov" || parent == "udta") && name == "meta") {
                std::vector<std::string> meta_keys;
                ok = stop - payload >= 4 && parse_mp4_boxes(data, payload + 4, stop, name, depth + 1, include_raw, result, error, &meta_keys);
                if (!ok && error.empty())
                    error = "truncated MP4 meta box";
            } else if (parent == "ilst") {
                for (size_t item = payload; item < stop;) {
                    const size_t item_size = stop - item >= 8 ? read_u32_be(data, item) : 0;
                    const bool is_data     = item_size >= 8 && memcmp(data.data() + item + 4, "data", 4) == 0;
                    if (item_size < (is_data ? 16u : 8u) || item_size > stop - item) {
                        error = "invalid MP4 metadata item";
                        ok    = false;
                        break;
                    }
                    if (is_data) {
                        push_entry(result, {{"entry_type", "tag"},
                                                     {"name", name},
                                                     {"metadata_like", true},
                                                     {"data", {{"text", bytes_to_string(data.data() + item + 16, data.data() + item + item_size)}}}});
                        break;
                    }
                    item += item_size;
                }
            }
            if (!ok)
                return false;
            offset = stop;
        }
        return true;
    }

    static bool parse_mp4(const Bytes& data, bool include_raw, json& result, std::string& error) {
        result = {{"format", "MP4"}, {"entries", json::array()}};
        return parse_mp4_boxes(data, 0, data.size(), "", 0, include_raw, result, error);
    }

    using ContainerParser = bool (*)(const Bytes&, bool, json&, std::string&);

    ContainerParser find_container_parser(const Bytes& data) {
        if (data.size() >= 8 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G')
            return parse_png;
        if (data.size() >= 2 && data[0] == 0xFF && data[1] == 0xD8)
            return parse_jpeg;
        if (data.size() >= 12 && memcmp(data.data(), "RIFF", 4) == 0 && memcmp(data.data() + 8, "WEBP", 4) == 0)
            return parse_webp;
        if (data.size() >= 12 && memcmp(data.data(), "RIFF", 4) == 0 && memcmp(data.data() + 8, "AVI ", 4) == 0)
            return parse_avi;
        if (data.size() >= 4 && read_u32_be(data, 0) == 0x1A45DFA3)
            return parse_webm;
        if (data.size() >= 8 && memcmp(data.data() + 4, "ftyp", 4) == 0)
            return parse_mp4;
        return nullptr;
    }

}  // namespace sd::metadata_reader

namespace sd::metadata {
    namespace {
        json found(std::string source) {
            return {{"status", "found"}, {"source", std::move(source)}};
        }

        json xmp_dgl(const std::string& xml) {
            constexpr std::string_view open = "<sdcpp:dgl>", close = "</sdcpp:dgl>";
            const auto start = xml.find(open);
            if (start == std::string::npos ||
                xml.find("xmlns:sdcpp=\"https://github.com/leejet/stable-diffusion.cpp/ns/1.0/\"") == std::string::npos)
                return {};
            const auto end = xml.find(close, start);
            if (end == std::string::npos)
                return {{"status", "invalid"}};
            constexpr std::pair<std::string_view, char> entities[] = {{"&amp;", '&'}, {"&lt;", '<'}, {"&gt;", '>'}, {"&quot;", '"'}, {"&apos;", '\''}};
            std::string source;
            for (size_t offset = start + open.size(); offset < end;) {
                const char c = xml[offset];
                if (c == '<')
                    return {{"status", "invalid"}};
                if (c != '&') {
                    source.push_back(c);
                    ++offset;
                    continue;
                }
                const auto match = std::find_if(std::begin(entities), std::end(entities), [&](const auto& entity) {
                    return xml.compare(offset, entity.first.size(), entity.first) == 0;
                });
                if (match == std::end(entities))
                    return {{"status", "invalid"}};
                source.push_back(match->second);
                offset += match->first.size();
            }
            return found(std::move(source));
        }

        json entry_dgl(const json& entry) {
            const auto type = entry.value("entry_type", "");
            const auto name = entry.value("name", "");
            if (!entry.contains("data") || !entry["data"].is_object())
                return {};
            const auto& data = entry["data"];
            if ((name == "tEXt" || name == "zTXt" || name == "iTXt") && data.value("keyword", "") == "dgl")
                return data.contains("text") ? found(data["text"]) : json{{"status", "invalid"}};
            if (data.value("label", "") == "dgl")
                return found(data.value("text", ""));
            if (data.value("type", "") == "XMP")
                return xmp_dgl(data.value("xml", ""));
            // AVI INFO IDs are FourCCs; FFmpeg upper-cases Matroska tag names.
            if ((type == "chunk" && name == "IDGL") || (type == "tag" && (name == "DGL" || name == "dgl")))
                return found(data.value("text", ""));
            return {};
        }
    }

    static json read_media_metadata(const uint8_t* data, size_t size, bool include_raw) {
        const metadata_reader::Bytes bytes{data, size};
        const auto parser = metadata_reader::find_container_parser(bytes);
        if (!parser)
            return {{"format", "unknown"}, {"entries", json::array()}, {"dgl", {{"status", "unsupported"}}}};
        json report;
        std::string error;
        if (!parser(bytes, include_raw, report, error))
            throw std::runtime_error(error);
        json dgl = {{"status", "missing"}};
        for (const auto& entry : report["entries"]) {
            auto result = entry_dgl(entry);
            if (!result.empty()) {
                dgl = std::move(result);
                break;
            }
        }
        report["dgl"] = std::move(dgl);
        return report;
    }
}

static thread_local std::string media_metadata_json;

const char* sd_read_media_metadata(const void* data, size_t size, bool include_raw) {
    const char* result = nullptr;
    sd::api::call([&] {
        if (!data && size)
            return sd::api::error(SD_STATUS_INVALID_ARGUMENT, nullptr, "data is required");
        media_metadata_json = sd::metadata::read_media_metadata(static_cast<const uint8_t*>(data), size, include_raw)
                                  .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        result              = media_metadata_json.c_str();
        return SD_STATUS_OK;
    },
                  SD_STATUS_LOAD_FAILED);
    return result;
}
