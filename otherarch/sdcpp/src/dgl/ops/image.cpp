#include "dgl/ops/image.h"
#include "api/metadata.h"
#include "core/file_access.h"
#include "core/ggml_tensor_utils.h"
#include "dgl/ops/media_encoding.h"
#include "dgl/ops/media_input.h"
#include "dgl/ops/tensor.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_WINDOWS_UTF8
#include "stb_image.h"
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBIW_WINDOWS_UTF8
#include "stb_image_write.h"

#ifdef SD_USE_WEBP
#include <webp/decode.h>
#include <webp/encode.h>
#include <webp/mux.h>
#endif

namespace sd::dgl::ops {

    static void validate_image_shape(int64_t width, int64_t height, int64_t channels) {
        if (width <= 0 || height <= 0 || width > 16384 || height > 16384 ||
            width * height > 64 * 1024 * 1024 || (channels != 1 && channels != 3 && channels != 4))
            throw std::runtime_error("invalid image dimensions or channels (expected 1, 3 or 4)");
    }

    std::shared_ptr<sd_tensor_t> allocate_image(int width, int height, int channels) {
        validate_image_shape(width, height, channels);
        return make_tensor(SD_TENSOR_U8, std::vector<int64_t>{channels, width, height});
    }

    std::shared_ptr<sd_tensor_t> copy_image(const sd::Image& image) {
        validate_image_shape(image.width, image.height, image.channel);
        return make_tensor(SD_TENSOR_U8, std::vector<int64_t>{image.channel, image.width, image.height},
                           image.data, size_t(image.width) * image.height * image.channel);
    }

    sd::Image image_view(const sd_tensor_t& tensor) {
        const auto& shape = tensor.shape();
        if (tensor.type != SD_TENSOR_U8 || shape.size() != 3)
            throw std::runtime_error("image requires a U8 tensor with shape [channels, width, height]");
        validate_image_shape(shape[1], shape[2], shape[0]);
        return {uint32_t(shape[1]), uint32_t(shape[2]), uint32_t(shape[0]), const_cast<uint8_t*>(static_cast<const uint8_t*>(tensor.data()))};
    }

    std::shared_ptr<sd_tensor_t> decode_video_jpeg(const std::vector<uint8_t>& bytes, int width, int height) {
        int w = 0, h = 0, channels = 0;
        if (bytes.size() < 2 || bytes[0] != 0xff || bytes[1] != 0xd8 ||
            !stbi_info_from_memory(bytes.data(), int(bytes.size()), &w, &h, &channels) || w != width || h != height)
            throw std::runtime_error("invalid MJPEG frame dimensions");
        validate_image_shape(width, height, 3);
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(stbi_load_from_memory(bytes.data(), int(bytes.size()), &w, &h, &channels, 3), stbi_image_free);
        if (!pixels || w != width || h != height)
            throw std::runtime_error("cannot decode MJPEG frame");
        return copy_image({uint32_t(width), uint32_t(height), 3, pixels.get()});
    }

    std::vector<uint8_t> encode_video_jpeg(const sd::Image& image, int quality) {
        std::vector<uint8_t> bytes;
        auto append = [](void* context, void* data, int size) {
            auto& output = *static_cast<std::vector<uint8_t>*>(context);
            auto first   = static_cast<const uint8_t*>(data);
            output.insert(output.end(), first, first + size);
        };
        // Keep stb's subsampled JPEG path for compatibility with MJPEG players.
        if (!stbi_write_jpg_to_func(append, &bytes, image.width, image.height, 3, image.data, std::min(quality, 90)))
            throw std::runtime_error("cannot encode MJPEG frame");
        return bytes;
    }

    static const char* base64_alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    void decode_base64(const std::string& text, uint8_t* bytes, size_t size) {
        if (text.size() != (size + 2) / 3 * 4)
            throw std::runtime_error("base64 length does not match tensor dimensions");
        size_t output = 0;
        for (size_t i = 0; i < text.size(); i += 4) {
            uint32_t n = 0;
            for (size_t j = 0; j < 4; ++j) {
                bool padding = i + 4 == text.size() && ((j == 3 && size % 3 != 0) || (j == 2 && size % 3 == 1));
                if (padding) {
                    if (text[i + j] != '=')
                        throw std::runtime_error("invalid base64 padding");
                    n <<= 6;
                } else {
                    const char* p = text[i + j] == '\0' ? nullptr : std::strchr(base64_alphabet, text[i + j]);
                    if (!p)
                        throw std::runtime_error("invalid base64 character");
                    n = (n << 6) | uint32_t(p - base64_alphabet);
                }
            }
            if (i + 4 == text.size() && ((size % 3 == 1 && (n & 0xffff)) || (size % 3 == 2 && (n & 0xff))))
                throw std::runtime_error("nonzero base64 padding bits");
            if (output < size)
                bytes[output++] = uint8_t(n >> 16);
            if (output < size)
                bytes[output++] = uint8_t(n >> 8);
            if (output < size)
                bytes[output++] = uint8_t(n);
        }
    }

    struct Region {
        int x, y, width, height;
    };

    static Region region_at(const sd::Tensor<int64_t>& boxes, int64_t index) {
        const auto* box = boxes.data() + index * 4;
        return {int(box[0]), int(box[1]), int(box[2]), int(box[3])};
    }

    void validate_region_boxes(const sd::Tensor<int64_t>& boxes, int64_t width, int64_t height) {
        if (width < 1 || width > 16384 || height < 1 || height > 16384)
            throw std::runtime_error("region canvas width and height must be in [1, 16384]");
        if (boxes.dim() != 2 || boxes.shape()[0] != 4 || boxes.shape()[1] > 10000)
            throw std::runtime_error("region boxes require I64 [4,N] with at most 10000 boxes");
        for (int64_t i = 0; i < boxes.shape()[1]; ++i) {
            const auto* box  = boxes.data() + i * 4;
            const auto label = "region box " + std::to_string(i);
            if (box[0] < 0 || box[1] < 0)
                throw std::runtime_error(label + " has negative coordinates");
            if (box[2] <= 0 || box[3] <= 0)
                throw std::runtime_error(label + " must have positive width and height");
            if (box[0] >= width || box[1] >= height || box[2] > width - box[0] || box[3] > height - box[1])
                throw std::runtime_error(label + " lies outside the canvas");
        }
    }

    sd::Tensor<int64_t> boxes_from_detections(const sd::Tensor<float>& xyxy, int64_t width, int64_t height) {
        if (width < 1 || width > 16384 || height < 1 || height > 16384)
            throw std::runtime_error("region canvas width and height must be in [1, 16384]");
        if (xyxy.dim() != 2 || xyxy.shape()[0] != 4 || xyxy.shape()[1] > 4096)
            throw std::runtime_error("detections.xyxy requires F32 [4,N] with at most 4096 boxes");
        std::vector<int64_t> boxes;
        boxes.reserve(size_t(xyxy.shape()[1]) * 4);
        for (int64_t i = 0; i < xyxy.shape()[1]; ++i) {
            const auto* d = xyxy.data() + i * 4;
            for (int j = 0; j < 4; ++j)
                if (!std::isfinite(d[j]))
                    throw std::runtime_error("detection " + std::to_string(i) + " coordinates must be finite");
            const auto x      = int64_t(std::clamp(std::floor(d[0]), 0.f, float(width)));
            const auto y      = int64_t(std::clamp(std::floor(d[1]), 0.f, float(height)));
            const auto right  = int64_t(std::clamp(std::ceil(d[2]), 0.f, float(width)));
            const auto bottom = int64_t(std::clamp(std::ceil(d[3]), 0.f, float(height)));
            if (right > x && bottom > y)
                boxes.insert(boxes.end(), {x, y, right - x, bottom - y});
        }
        const auto count = int64_t(boxes.size() / 4);
        return sd::Tensor<int64_t>({4, count}, std::move(boxes));
    }

    std::shared_ptr<sd_tensor_t> decode_image(const std::vector<uint8_t>& bytes, int requested_channels, bool strict_channels) {
        if (bytes.empty() || bytes.size() > media_decode_limit)
            throw std::runtime_error("invalid image input size");
        if (bytes.size() >= 12 && !std::memcmp(bytes.data(), "RIFF", 4) && !std::memcmp(bytes.data() + 8, "WEBP", 4)) {
#ifdef SD_USE_WEBP
            WebPBitstreamFeatures features{};
            if (WebPGetFeatures(bytes.data(), bytes.size(), &features) != VP8_STATUS_OK)
                throw std::runtime_error("invalid WebP image");
            const int channels        = features.has_alpha ? 4 : 3;
            const int output_channels = requested_channels ? requested_channels : channels;
            if (strict_channels && output_channels > channels)
                throw std::runtime_error("image has fewer channels than requested");
            auto image                 = allocate_image(features.width, features.height, output_channels);
            const int decoded_channels = output_channels == 4 ? 4 : 3;
            std::vector<uint8_t> rgb(output_channels == 1 ? size_t(features.width) * features.height * 3 : 0);
            auto* destination = rgb.empty() ? static_cast<uint8_t*>(image->mutable_data()) : rgb.data();
            const auto stride = features.width * decoded_channels;
            auto decode       = decoded_channels == 4 ? WebPDecodeRGBAInto : WebPDecodeRGBInto;
            if (!decode(bytes.data(), bytes.size(), destination, size_t(stride) * features.height, stride))
                throw std::runtime_error("cannot decode WebP image");
            auto* gray = static_cast<uint8_t*>(image->mutable_data());
            for (size_t i = 0; i < rgb.size() / 3; ++i)
                gray[i] = uint8_t((77 * rgb[3 * i] + 150 * rgb[3 * i + 1] + 29 * rgb[3 * i + 2]) >> 8);
            return image;
#else
            throw UnsupportedMedia("WebP image input requires a build with SD_WEBP=ON");
#endif
        }
        int width, height, channels;
        const auto length = int(bytes.size());
        if (!stbi_info_from_memory(bytes.data(), length, &width, &height, &channels))
            throw std::runtime_error("cannot identify image input");
        const int output_channels = requested_channels ? requested_channels : (channels == 2 ? 4 : channels);
        validate_image_shape(width, height, output_channels);
        if (strict_channels && requested_channels > channels)
            throw std::runtime_error("image has fewer channels than requested");
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
            stbi_load_from_memory(bytes.data(), length, &width, &height, &channels, output_channels), stbi_image_free);
        if (!pixels)
            throw std::runtime_error("image decode failed");
        return copy_image({uint32_t(width), uint32_t(height), uint32_t(output_channels), pixels.get()});
    }

    std::shared_ptr<sd_tensor_t> read_image_tensor(const std::string& path, int requested_channels, bool strict_channels) {
        MediaInput input(std::filesystem::u8path(path));
        if (input.size() > media_decode_limit)
            throw std::runtime_error("image input exceeds 256 MiB");
        return decode_image(input.read(0, size_t(input.size())), requested_channels, strict_channels);
    }

    std::vector<std::shared_ptr<sd_tensor_t>> read_image_directory(const std::filesystem::path& path, size_t max_images, int channels) {
        require_file_access(path.u8string(), SD_DGL_FILE_READ);
        std::vector<std::filesystem::path> paths;
        for (const auto& entry : std::filesystem::directory_iterator(path)) {
            auto extension = entry.path().extension().u8string();
            std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (entry.is_regular_file() && (extension == ".png" || extension == ".jpg" || extension == ".jpeg" || extension == ".bmp"))
                paths.push_back(entry.path());
        }
        std::sort(paths.begin(), paths.end());
        if (max_images && paths.size() > max_images)
            paths.resize(max_images);
        if (paths.empty())
            throw std::runtime_error("image directory has no supported images");
        std::vector<std::shared_ptr<sd_tensor_t>> images;
        size_t bytes = 0;
        for (const auto& file : paths) {
            auto image = read_image_tensor(file.u8string(), channels);
            if (image->bytes > 256 * 1024 * 1024 - bytes)
                throw std::runtime_error("image directory exceeds 256 MiB");
            bytes += image->bytes;
            images.push_back(std::move(image));
        }
        return images;
    }

    std::vector<std::shared_ptr<sd_tensor_t>> crop_regions(const sd_tensor_t& input, const sd::Tensor<int64_t>& boxes) {
        const auto image = image_view(input);
        validate_region_boxes(boxes, image.width, image.height);
        std::vector<std::shared_ptr<sd_tensor_t>> crops;
        crops.reserve(size_t(boxes.shape()[1]));
        for (int64_t i = 0; i < boxes.shape()[1]; ++i) {
            const auto r = region_at(boxes, i);
            crops.push_back(crop_tensor(input, {1, 2}, {r.x, r.y}, {r.width, r.height}));
        }
        return crops;
    }

    std::shared_ptr<sd_tensor_t> paste_regions(const sd_tensor_t& background, const sd::Tensor<int64_t>& boxes, const std::vector<std::shared_ptr<sd_tensor_t>>& items) {
        const auto source = image_view(background);
        validate_region_boxes(boxes, source.width, source.height);
        if (items.size() != size_t(boxes.shape()[1]))
            throw std::runtime_error("foreground count does not match region boxes");
        auto result      = copy_image(source);
        const auto image = image_view(*result);
        for (size_t i = 0; i < items.size(); ++i) {
            const auto r = region_at(boxes, int64_t(i));
            auto patch   = items[i];
            if (!patch || image_view(*patch).channel != image.channel)
                throw std::runtime_error("region foreground channels differ from the background");
            auto resized    = interpolate_tensor(*patch, {r.width, r.height}, {1, 2}, "bilinear", false);
            const auto view = image_view(*resized);
            for (int y = 0; y < r.height; ++y)
                std::memcpy(image.data + (size_t(y + r.y) * image.width + r.x) * image.channel,
                            view.data + size_t(y) * r.width * image.channel, size_t(r.width) * image.channel);
        }
        return result;
    }

#ifdef SD_USE_WEBP
    static std::vector<uint8_t> encode_lossless_webp(const uint8_t* pixels, int width, int height, bool alpha) {
        WebPConfig config{};
        WebPPicture picture{};
        if (!WebPConfigPreset(&config, WEBP_PRESET_DEFAULT, 70.f) || !WebPPictureInit(&picture))
            throw std::runtime_error("cannot initialize WebP encoder");
        config.lossless = 1;
        config.exact    = 1;
        WebPMemoryWriter writer{};
        WebPMemoryWriterInit(&writer);
        std::unique_ptr<WebPMemoryWriter, decltype(&WebPMemoryWriterClear)> output(&writer, WebPMemoryWriterClear);
        std::unique_ptr<WebPPicture, decltype(&WebPPictureFree)> frame(&picture, WebPPictureFree);
        picture.use_argb    = 1;
        picture.width       = width;
        picture.height      = height;
        picture.writer      = WebPMemoryWrite;
        picture.custom_ptr  = &writer;
        const bool imported = alpha ? WebPPictureImportRGBA(&picture, pixels, width * 4)
                                    : WebPPictureImportRGB(&picture, pixels, width * 3);
        if (!imported || !WebPEncode(&config, &picture))
            throw std::runtime_error("cannot encode WebP image");
        return {writer.mem, writer.mem + writer.size};
    }
#endif

    std::vector<uint8_t> encode_image(const sd_tensor_t& input, const std::string& metadata, const std::string& format, int quality) {
        const auto image = image_view(input);
        std::vector<uint8_t> bytes;
        auto append = [](void* context, void* data, int size) {
            auto& output      = *static_cast<std::vector<uint8_t>*>(context);
            const auto* first = static_cast<const uint8_t*>(data);
            output.insert(output.end(), first, first + size);
        };
        if (format == "webp") {
#ifdef SD_USE_WEBP
            std::vector<uint8_t> rgb;
            if (image.channel == 1) {
                rgb.resize(size_t(image.width) * image.height * 3);
                for (size_t i = 0; i < rgb.size(); ++i)
                    rgb[i] = image.data[i / 3];
            }
            if (quality >= 100) {
                bytes = encode_lossless_webp(rgb.empty() ? image.data : rgb.data(), image.width, image.height, image.channel == 4);
                embed_webp_metadata(bytes, metadata);
                return bytes;
            }
            uint8_t* raw       = nullptr;
            const size_t count = image.channel == 4 ? WebPEncodeRGBA(image.data, image.width, image.height, image.width * 4, float(quality), &raw)
                                                    : WebPEncodeRGB(rgb.empty() ? image.data : rgb.data(), image.width, image.height, image.width * 3, float(quality), &raw);
            std::unique_ptr<uint8_t, decltype(&WebPFree)> encoded(raw, WebPFree);
            if (!count)
                throw std::runtime_error("cannot encode WebP image");
            bytes.assign(raw, raw + count);
            embed_webp_metadata(bytes, metadata);
            return bytes;
#else
            throw UnsupportedMedia("WebP image output requires a build with SD_WEBP=ON");
#endif
        }
        if (format != "png" && format != "jpeg")
            throw UnsupportedMedia("unsupported image output format '" + format + "'");
        const auto parameters = metadata.empty() ? std::string{} : sd::api::generation_metadata(metadata).value("infotext", "");
        const bool ok         = format == "jpeg"
                                    ? stbi_write_jpg_to_func(append, &bytes, image.width, image.height, image.channel, image.data, quality) &&
                                          sd::metadata::embed_jpeg_metadata(bytes, metadata, parameters)
                                    : stbi_write_png_to_func(append, &bytes, image.width, image.height, image.channel, image.data, image.width * image.channel) &&
                                          sd::metadata::embed_png_metadata(bytes, metadata, parameters);
        if (!ok)
            throw std::runtime_error("cannot encode image or generation metadata");
        return bytes;
    }

    void embed_webp_metadata(std::vector<uint8_t>& bytes, const std::string& metadata) {
#ifdef SD_USE_WEBP
        if (metadata.empty())
            return;
        const WebPData source{bytes.data(), bytes.size()};
        std::unique_ptr<WebPMux, decltype(&WebPMuxDelete)> mux(WebPMuxCreate(&source, 0), WebPMuxDelete);
        const auto xmp = sd::metadata::generation_xmp(metadata, sd::api::generation_metadata(metadata).value("infotext", ""));
        const WebPData chunk{reinterpret_cast<const uint8_t*>(xmp.data()), xmp.size()};
        if (!mux || WebPMuxSetChunk(mux.get(), "XMP ", &chunk, 1) != WEBP_MUX_OK)
            throw std::runtime_error("cannot set WebP generation metadata");
        WebPData assembled{};
        if (WebPMuxAssemble(mux.get(), &assembled) != WEBP_MUX_OK)
            throw std::runtime_error("cannot assemble WebP output");
        std::unique_ptr<WebPData, decltype(&WebPDataClear)> encoded(&assembled, WebPDataClear);
        std::vector<uint8_t> result(assembled.bytes, assembled.bytes + assembled.size);
        mux.reset();
        bytes = std::move(result);
#endif
    }

    void save_image(const sd_tensor_t& input, const std::string& path, const std::string& metadata, int quality) {
        require_file_access(path, SD_DGL_FILE_WRITE);
        const auto output = std::filesystem::u8path(path);
        write_media_file(output, encode_image(input, metadata, media_path_format(output), quality));
    }

    void copy_video_frame(sd::Tensor<float>& video, const sd::Tensor<float>& frame, size_t index) {
        const auto& shape      = video.shape();
        const auto plane_size  = size_t(shape[0]) * size_t(shape[1]);
        const auto frame_count = size_t(shape[2]);
        for (size_t channel = 0; channel < size_t(shape[3]); ++channel) {
            const auto offset = (channel * frame_count + index) * plane_size;
            std::copy_n(frame.data() + channel * plane_size, plane_size, video.data() + offset);
        }
    }
    sd::Tensor<float> image_to_f32(const sd_tensor_t& tensor) {
        const auto& s = tensor.shape();
        if (tensor.type != SD_TENSOR_U8 || (s.size() != 3 && s.size() != 4) || s[0] < 1 || s[0] > 4 ||
            s[1] < 1 || s[1] > 16384 || s[2] < 1 || s[2] > 16384 || (s.size() == 4 && s[3] < 1)) {
            throw std::runtime_error("expected a U8 tensor with channels, width, height and optional time");
        }
        auto* data        = const_cast<uint8_t*>(static_cast<const uint8_t*>(tensor.data()));
        const auto stride = s[0] * s[1] * s[2];
        auto frame        = [&](int64_t i) {
            return sd_image_to_tensor({uint32_t(s[1]), uint32_t(s[2]), uint32_t(s[0]), data + i * stride});
        };
        if (s.size() == 3) {
            return frame(0);
        }
        const std::vector<int64_t> shape{s[1], s[2], s[3], s[0], 1};
        if (tensor.bytes > std::vector<float>().max_size()) {
            throw std::runtime_error("video pixel shape exceeds addressable float storage");
        }
        sd::Tensor<float> output(shape);
        for (int64_t i = 0; i < s[3]; ++i) {
            copy_video_frame(output, frame(i), size_t(i));
        }
        return output;
    }
    std::shared_ptr<sd_tensor_t> image_to_u8(const sd::Tensor<float>& tensor) {
        if (tensor.empty() || (tensor.dim() != 4 && tensor.dim() != 5)) {
            throw std::runtime_error("expected nonempty float pixels with width, height, optional time, channels and batch");
        }
        const auto& s       = tensor.shape();
        const auto channels = s[tensor.dim() == 5 ? 3 : 2];
        const auto frames   = tensor.dim() == 5 ? s[2] : 1;
        std::vector<int64_t> shape{channels, s[0], s[1]};
        if (tensor.dim() == 5) {
            shape.push_back(frames);
        }
        auto pixels       = make_tensor(SD_TENSOR_U8, std::move(shape));
        auto* data        = static_cast<uint8_t*>(pixels->mutable_data());
        const auto stride = pixels->bytes / size_t(frames);
        for (int64_t i = 0; i < frames; ++i) {
            std::unique_ptr<uint8_t, decltype(&std::free)> frame(tensor_to_sd_image(tensor, int(i)).data, std::free);
            std::memcpy(data + stride * size_t(i), frame.get(), stride);
        }
        return pixels;
    }
}  // namespace sd::dgl::ops
