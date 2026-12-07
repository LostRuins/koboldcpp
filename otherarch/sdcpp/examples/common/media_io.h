#ifndef __MEDIA_IO_H__
#define __MEDIA_IO_H__

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "resource_owners.hpp"

enum class EncodedImageFormat {
    JPEG,
    PNG,
    WEBP,
    UNKNOWN,
};

EncodedImageFormat encoded_image_format_from_path(const std::string& path);
inline sd_dgl_input_t media_path_input(const char* path) {
    sd_dgl_input_t input{};
    input.name         = "path";
    input.kind         = SD_DGL_INPUT_STRING;
    input.value.string = path;
    return input;
}
std::vector<std::string> media_output_formats(const char* kind);
std::optional<std::string> read_media_metadata(const std::string& path, const std::string& format, bool raw, bool brief, bool structural);

// parameters is the executed DGL source; empty disables generation metadata.
std::vector<uint8_t> encode_image_to_vector(EncodedImageFormat format,
                                            const uint8_t* image,
                                            int width,
                                            int height,
                                            int channels,
                                            const std::string& parameters = "",
                                            int quality                   = 90);

bool write_image_to_file(const std::string& path,
                         const uint8_t* image,
                         int width,
                         int height,
                         int channels,
                         const std::string& parameters = "",
                         int quality                   = 90);

// expected_channel == 0 preserves native channels (grayscale -> RGB, gray+alpha -> RGBA).
// out_channel receives the output channel count.
uint8_t* load_image_from_file(const char* image_path,
                              int& width,
                              int& height,
                              int& out_channel,
                              int expected_width   = 0,
                              int expected_height  = 0,
                              int expected_channel = 3);

bool load_sd_image_from_file(SDImage* image,
                             const char* image_path,
                             int expected_width   = 0,
                             int expected_height  = 0,
                             int expected_channel = 3);

uint8_t* load_image_from_memory(const char* image_bytes,
                                size_t size,
                                int& width,
                                int& height,
                                int& out_channel,
                                int expected_width   = 0,
                                int expected_height  = 0,
                                int expected_channel = 3);

int create_video_from_sd_images(const char* filename,
                                SDImage* images,
                                int num_images,
                                int fps,
                                int quality                      = 90,
                                const SDAudio* audio             = nullptr,
                                const std::string& parameters    = "",
                                const sd_tensor_t* packed_frames = nullptr);
std::vector<uint8_t> create_video_from_sd_images_to_vector(const std::string& output_format,
                                                           SDImage* images,
                                                           int num_images,
                                                           int fps,
                                                           int quality                      = 90,
                                                           const SDAudio* audio             = nullptr,
                                                           const std::string& parameters    = "",
                                                           std::string* mime_type           = nullptr,
                                                           const sd_tensor_t* packed_frames = nullptr);

bool write_wav_to_file(const std::string& path,
                       const float* interleaved_samples,
                       uint64_t sample_count,
                       uint32_t channels,
                       uint32_t sample_rate);

bool load_audio_from_file(const std::string& path,
                          std::vector<float>& interleaved_samples,
                          uint32_t& sample_rate,
                          uint32_t& channels);

/** Decodes audio into interleaved samples. */
bool load_audio_from_memory(const uint8_t* data,
                            size_t size,
                            std::vector<float>& interleaved_samples,
                            uint32_t& sample_rate,
                            uint32_t& channels);

#endif  // __MEDIA_IO_H__
