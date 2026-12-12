#include "media_io.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <sstream>

#include "json.hpp"

#define STB_IMAGE_RESIZE_STATIC
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize.h"

using MediaResult = std::unique_ptr<sd_dgl_result_t, decltype(&sd_dgl_result_free)>;

static MediaResult run_media(const std::string& source, const sd_dgl_input_t* inputs = nullptr, size_t count = 0) {
    std::unique_ptr<sd_dgl_ctx_t, decltype(&sd_dgl_ctx_free)> context(sd_dgl_ctx_create_once(), sd_dgl_ctx_free);
    sd_dgl_result_t* result = nullptr;
    if (!context || sd_dgl_run(context.get(), source.c_str(), inputs, count, &result) != SD_STATUS_OK)
        LOG_ERROR("media I/O failed: %s", sd_dgl_error());
    return MediaResult(result, sd_dgl_result_free);
}

static sd_dgl_input_t tensor_input(const char* name, const sd_tensor_t* tensor) {
    sd_dgl_input_t input{};
    input.name         = name;
    input.kind         = SD_DGL_INPUT_TENSOR;
    input.value.tensor = tensor;
    return input;
}

static sd_dgl_input_t bytes_input(const char* name, const void* data, size_t size) {
    sd_dgl_input_t input{};
    input.name        = name;
    input.kind        = SD_DGL_INPUT_BYTES;
    input.value.bytes = {data, size};
    return input;
}

static std::vector<uint8_t> encoded_result(const MediaResult& result, std::string* mime_type = nullptr) {
    if (!result)
        return {};
    const auto* root  = sd_dgl_result_root(result.get());
    const void* bytes = nullptr;
    size_t size       = 0;
    if (sd_dgl_value_get_bytes(sd_dgl_value_field(root, "data"), &bytes, &size) != SD_STATUS_OK || !size)
        return {};
    if (mime_type) {
        const char* mime = nullptr;
        size_t length    = 0;
        if (sd_dgl_value_get_string(sd_dgl_value_field(root, "mime_type"), &mime, &length) != SD_STATUS_OK)
            return {};
        mime_type->assign(mime, length);
    }
    const auto* first = static_cast<const uint8_t*>(bytes);
    return {first, first + size};
}

std::vector<std::string> media_output_formats(const char* kind) {
    const auto result = run_media("fn main() { return media::supported_formats() }");
    if (!result)
        return {};
    const auto* formats = sd_dgl_value_field(sd_dgl_result_root(result.get()), kind);
    std::vector<std::string> names;
    for (size_t i = 0; i < sd_dgl_value_count(formats); ++i) {
        const char* value = nullptr;
        size_t size       = 0;
        if (sd_dgl_value_get_string(sd_dgl_value_at(formats, i), &value, &size) == SD_STATUS_OK)
            names.emplace_back(value, size);
    }
    return names;
}

std::optional<std::string> read_media_metadata(const std::string& path, const std::string& format, bool raw, bool brief, bool structural) {
    const auto input  = media_path_input(path.c_str());
    const auto source = std::string("fn main(path) { return media::read_metadata(path") +
                        ", format=" + nlohmann::json(format).dump() +
                        ", raw=" + (raw ? "true" : "false") +
                        ", brief=" + (brief ? "true" : "false") +
                        ", structural=" + (structural ? "true" : "false") + ") }";
    const auto result = run_media(source, &input, 1);
    if (!result)
        return std::nullopt;
    const char* text = nullptr;
    size_t size      = 0;
    if (sd_dgl_value_get_string(sd_dgl_result_root(result.get()), &text, &size) != SD_STATUS_OK)
        return std::nullopt;
    return std::string(text, size);
}

EncodedImageFormat encoded_image_format_from_path(const std::string& path) {
    auto ext = std::filesystem::u8path(path).extension().u8string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (ext == ".jpg" || ext == ".jpeg" || ext == ".jpe")
        return EncodedImageFormat::JPEG;
    if (ext == ".png")
        return EncodedImageFormat::PNG;
    if (ext == ".webp")
        return EncodedImageFormat::WEBP;
    return EncodedImageFormat::UNKNOWN;
}

std::vector<uint8_t> encode_image_to_vector(EncodedImageFormat format, const uint8_t* image, int width, int height, int channels, const std::string& parameters, int quality) {
    const char* name = format == EncodedImageFormat::JPEG ? "jpeg" : format == EncodedImageFormat::PNG ? "png"
                                                                 : format == EncodedImageFormat::WEBP  ? "webp"
                                                                                                       : nullptr;
    if (!name || !image || width < 1 || height < 1 || (channels != 1 && channels != 3 && channels != 4))
        return {};
    const auto tensor = image_tensor({uint32_t(width), uint32_t(height), uint32_t(channels), const_cast<uint8_t*>(image)});
    if (!tensor)
        return {};
    const auto input  = tensor_input("pixels", tensor.get());
    const auto source = "fn main(pixels) { return image::encode(pixels, format=" + nlohmann::json(name).dump() +
                        ", metadata=" + nlohmann::json(parameters).dump() +
                        ", quality=" + std::to_string(std::clamp(quality, 1, 100)) + ") }";
    return encoded_result(run_media(source, &input, 1));
}

bool write_image_to_file(const std::string& path, const uint8_t* image, int width, int height, int channels, const std::string& parameters, int quality) {
    if (!image || width < 1 || height < 1 || (channels != 1 && channels != 3 && channels != 4))
        return false;
    const auto tensor = image_tensor({uint32_t(width), uint32_t(height), uint32_t(channels), const_cast<uint8_t*>(image)});
    if (!tensor)
        return false;
    const sd_dgl_input_t inputs[] = {tensor_input("pixels", tensor.get()), media_path_input(path.c_str())};
    const auto source             = "fn main(pixels,path) { image::save(path, pixels, metadata=" + nlohmann::json(parameters).dump() +
                                    ", quality=" + std::to_string(std::clamp(quality, 1, 100)) + ") }";
    return bool(run_media(source, inputs, 2));
}

static uint8_t* image_pixels(const MediaResult& result, int& width, int& height, int& channels, int expected_width, int expected_height, bool promote_gray) {
    if (!result)
        return nullptr;
    const auto* tensor = sd_dgl_result_tensor(result.get(), "image");
    if (!tensor)
        return nullptr;
    const auto view = tensor_image_view(tensor);
    width           = int(view.width);
    height          = int(view.height);
    channels        = promote_gray && view.channel == 1 ? 3 : int(view.channel);
    int crop_x = 0, crop_y = 0, crop_w = width, crop_h = height;
    const bool resize = expected_width > 0 && expected_height > 0 && (width != expected_width || height != expected_height);
    if (resize) {
        const float src_aspect = float(width) / height;
        const float dst_aspect = float(expected_width) / expected_height;
        if (src_aspect > dst_aspect)
            crop_w = std::max(1, int(height * dst_aspect));
        else if (src_aspect < dst_aspect)
            crop_h = std::max(1, int(width / dst_aspect));
        crop_x = (width - crop_w) / 2;
        crop_y = (height - crop_h) / 2;
    }

    const uint8_t* pixels = view.data;
    std::vector<uint8_t> rgb;
    if (view.channel == 1 && channels == 3) {
        rgb.resize(size_t(width) * height * 3);
        for (size_t i = 0; i < rgb.size(); ++i)
            rgb[i] = pixels[i / 3];
        pixels = rgb.data();
    }
    pixels += (size_t(crop_y) * width + crop_x) * channels;
    const int out_width  = resize ? expected_width : width;
    const int out_height = resize ? expected_height : height;
    if (out_width > 16384 || out_height > 16384 || uint64_t(out_width) * out_height > 64 * 1024 * 1024)
        return nullptr;
    std::unique_ptr<uint8_t, FreeDeleter> out(static_cast<uint8_t*>(malloc(size_t(out_width) * out_height * channels)));
    if (!out)
        return nullptr;
    if (resize) {
        if (!stbir_resize(pixels, crop_w, crop_h, width * channels, out.get(), out_width, out_height, 0, STBIR_TYPE_UINT8,
                          channels, channels == 4 ? 3 : STBIR_ALPHA_CHANNEL_NONE, 0,
                          STBIR_EDGE_CLAMP, STBIR_EDGE_CLAMP, STBIR_FILTER_BOX, STBIR_FILTER_BOX, STBIR_COLORSPACE_SRGB, nullptr))
            return nullptr;
    } else {
        std::memcpy(out.get(), pixels, size_t(width) * height * channels);
    }
    width  = out_width;
    height = out_height;
    return out.release();
}

uint8_t* load_image_from_file(const char* path, int& width, int& height, int& out_channel, int expected_width, int expected_height, int expected_channel) {
    const auto input  = media_path_input(path);
    const auto source = "fn main(path) { return { image=image::load(path, channels=" +
                        std::to_string(expected_channel) + ", strict_channels=true) } }";
    return image_pixels(run_media(source, &input, 1), width, height, out_channel, expected_width, expected_height, expected_channel == 0);
}

bool load_sd_image_from_file(SDImage* image, const char* path, int expected_width, int expected_height, int expected_channel) {
    int width = 0, height = 0, channels = 0;
    auto* pixels = load_image_from_file(path, width, height, channels, expected_width, expected_height, expected_channel);
    if (!pixels)
        return false;
    *image = {uint32_t(width), uint32_t(height), uint32_t(channels), pixels};
    return true;
}

uint8_t* load_image_from_memory(const char* bytes, size_t size, int& width, int& height, int& out_channel, int expected_width, int expected_height, int expected_channel) {
    const auto input  = bytes_input("data", bytes, size);
    const auto source = "fn main(data) { return { image=image::decode(data, channels=" +
                        std::to_string(expected_channel) + ", strict_channels=true) } }";
    return image_pixels(run_media(source, &input, 1), width, height, out_channel, expected_width, expected_height, expected_channel == 0);
}

static MediaResult write_video(const char* filename, const std::string& format, const SDImage* images, int count, int fps, int quality, const SDAudio* audio, const std::string& parameters, const sd_tensor_t* packed_frames) {
    if (!images || count < 1 || (images[0].channel != 1 && images[0].channel != 3 && images[0].channel != 4))
        return MediaResult(nullptr, sd_dgl_result_free);
    auto frames = packed_frames ? SDTensorPtr(sd_tensor_retain(packed_frames)) : frames_tensor(images, size_t(count));
    if (!frames)
        return MediaResult(nullptr, sd_dgl_result_free);
    const auto channels = sd_tensor_dim(frames.get(), 0);
    if (format != "webp" && channels != 3) {
        const auto* pixels = static_cast<const uint8_t*>(sd_tensor_data(frames.get()));
        const size_t n     = sd_tensor_byte_size(frames.get()) / size_t(channels);
        std::vector<uint8_t> rgb(n * 3);
        for (size_t i = 0; i < n; ++i) {
            for (size_t c = 0; c < 3; ++c)
                rgb[3 * i + c] = pixels[size_t(channels) * i + (channels == 1 ? 0 : c)];
        }
        const int64_t shape[] = {3, sd_tensor_dim(frames.get(), 1), sd_tensor_dim(frames.get(), 2), count};
        frames.reset(sd_tensor_create(SD_TENSOR_U8, 4, shape, rgb.data(), rgb.size()));
        if (!frames)
            return MediaResult(nullptr, sd_dgl_result_free);
    }
    SDTensorPtr samples;
    if (audio && audio->sample_count && format != "webp") {
        samples = audio_tensor(*audio);
        if (!samples)
            return MediaResult(nullptr, sd_dgl_result_free);
    }
    std::vector<sd_dgl_input_t> inputs{tensor_input("frames", frames.get())};
    if (samples)
        inputs.push_back(tensor_input("samples", samples.get()));
    if (filename)
        inputs.push_back(media_path_input(filename));
    std::ostringstream source;
    source << "fn main(frames" << (samples ? ",samples" : "") << (filename ? ",path" : "") << ") { ";
    if (filename)
        source << "video::save(path, ";
    else
        source << "return video::encode(";
    source << "{ frames=frames, fps_num=" << fps << ", fps_den=1 }";
    if (samples)
        source << ", audio={ samples=samples, sample_rate=" << audio->sample_rate << " }";
    if (!filename)
        source << ", format=" << nlohmann::json(format).dump();
    source << ", quality=" << std::clamp(quality, 1, 100) << ", audio_format=\"pcm16\", metadata="
           << nlohmann::json(parameters).dump() << ") }";
    return run_media(source.str(), inputs.data(), inputs.size());
}

std::vector<uint8_t> create_video_from_sd_images_to_vector(const std::string& format, SDImage* images, int count, int fps, int quality, const SDAudio* audio, const std::string& parameters, std::string* mime_type, const sd_tensor_t* packed_frames) {
    return encoded_result(write_video(nullptr, format, images, count, fps, quality, audio, parameters, packed_frames), mime_type);
}

int create_video_from_sd_images(const char* filename, SDImage* images, int count, int fps, int quality, const SDAudio* audio, const std::string& parameters, const sd_tensor_t* packed_frames) {
    auto format = std::filesystem::u8path(filename).extension().u8string();
    std::transform(format.begin(), format.end(), format.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (!format.empty())
        format.erase(0, 1);
    return write_video(filename, format, images, count, fps, quality, audio, parameters, packed_frames) ? 0 : -1;
}

bool write_wav_to_file(const std::string& path, const float* samples, uint64_t count, uint32_t channels, uint32_t rate) {
    const auto tensor = audio_tensor({rate, channels, count, const_cast<float*>(samples)});
    if (!tensor)
        return false;
    const sd_dgl_input_t inputs[] = {tensor_input("samples", tensor.get()), media_path_input(path.c_str())};
    const auto source             = "fn main(samples,path) { audio::save(path, { samples=samples, sample_rate=" +
                                    std::to_string(rate) + " }, format=\"pcm16\") }";
    return bool(run_media(source, inputs, 2));
}

static bool read_audio_result(const MediaResult& result, std::vector<float>& samples, uint32_t& rate, uint32_t& channels) {
    if (!result)
        return false;
    const auto* tensor  = sd_dgl_result_tensor(result.get(), "samples");
    int64_t sample_rate = 0;
    if (!tensor || sd_dgl_value_get_int(sd_dgl_value_field(sd_dgl_result_root(result.get()), "sample_rate"), &sample_rate) != SD_STATUS_OK)
        return false;
    const auto* first = static_cast<const float*>(sd_tensor_data(tensor));
    const auto count  = sd_tensor_byte_size(tensor) / sizeof(*first);
    if (!count)
        return false;
    samples.assign(first, first + count);
    rate     = uint32_t(sample_rate);
    channels = uint32_t(sd_tensor_dim(tensor, 0));
    return true;
}

bool load_audio_from_file(const std::string& path, std::vector<float>& samples, uint32_t& rate, uint32_t& channels) {
    const auto input = media_path_input(path.c_str());
    return read_audio_result(run_media("fn main(path) { return audio::load(path) }", &input, 1), samples, rate, channels);
}

bool load_audio_from_memory(const uint8_t* data, size_t size, std::vector<float>& samples, uint32_t& rate, uint32_t& channels) {
    const auto input = bytes_input("data", data, size);
    return read_audio_result(run_media("fn main(data) { return audio::decode(data) }", &input, 1), samples, rate, channels);
}
