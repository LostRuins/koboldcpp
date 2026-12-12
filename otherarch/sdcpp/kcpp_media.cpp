// kcpp_media.cpp — implementations for kcpp_media.h (read-only media views
// over shared storage, pixels and audio samples, for the sdcpp boundary).
// Owned by Koboldcpp.

#include "kcpp_media.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "otherarch/utils.h"      // kcpp_base64_encode/decode, kcpp_decode_audio_file_from_buf
#include "otherarch/webp_image.h" // kcpp_decode_webp_from_memory
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#include "stb_image_write.h"

#include "stb_image_resize.h"

#include "avi_writer.h" // create_gif_buf_msf, create_mjpg_avi_membuf
#include "webp/encode.h"
#include "webp/mux.h"

// Encodes an array of RGB, RGBA or grayscale frames into an animated WebP.
// The returned buffer uses malloc so the caller can release it with free().
static int create_animated_webp_buf(const KcppImages& images,
                                    int fps,
                                    uint8_t** out_data,
                                    size_t* out_len) {
    if (out_data == nullptr || out_len == nullptr) {
        return -1;
    }
    *out_data = nullptr;
    *out_len  = 0;

    if (images.empty() || fps <= 0 ||
        !images.at(0).valid() ||
        images.at(0).w > WEBP_MAX_DIMENSION || images.at(0).h > WEBP_MAX_DIMENSION) {
        fprintf(stderr, "Invalid animated WebP input.\n");
        return -1;
    }

    const int width  = static_cast<int>(images.at(0).w);
    const int height = static_cast<int>(images.at(0).h);

    WebPAnimEncoderOptions anim_options;
    WebPConfig config;
    if (!WebPAnimEncoderOptionsInit(&anim_options) ||
        !WebPConfigPreset(&config, WEBP_PRESET_PICTURE, 80.0f)) {
        fprintf(stderr, "Failed to initialize the animated WebP encoder.\n");
        return -1;
    }

    // Avoid exhaustively encoding every compression/disposal candidate. Mixed
    // mode still uses heuristics to choose lossless coding when appropriate.
    anim_options.minimize_size = 0;
    anim_options.allow_mixed   = 1;
    config.method              = 3;
    config.thread_level        = 1;
    if (!WebPValidateConfig(&config)) {
        fprintf(stderr, "Invalid animated WebP encoder configuration.\n");
        return -1;
    }

    WebPAnimEncoder* encoder = WebPAnimEncoderNew(width, height, &anim_options);
    if (encoder == nullptr) {
        fprintf(stderr, "Failed to create the animated WebP encoder.\n");
        return -1;
    }

    int last_timestamp_ms = -1;
    for (int i = 0; i < (int)images.size(); ++i) {
        const KcppImage& image = images.at(i);
        if (!image.valid() || static_cast<int>(image.w) != width ||
            static_cast<int>(image.h) != height ||
            (image.c != 1 && image.c != 3 && image.c != 4)) {
            fprintf(stderr, "Animated WebP frame %d has invalid dimensions or channels.\n", i);
            WebPAnimEncoderDelete(encoder);
            return -1;
        }

        WebPPicture picture;
        if (!WebPPictureInit(&picture)) {
            fprintf(stderr, "Failed to initialize animated WebP frame %d.\n", i);
            WebPAnimEncoderDelete(encoder);
            return -1;
        }
        picture.use_argb = 1;
        picture.width    = width;
        picture.height   = height;

        int imported = 0;
        std::vector<uint8_t> rgb_buffer;
        if (image.c == 1) {
            const size_t pixel_count = static_cast<size_t>(width) * static_cast<size_t>(height);
            rgb_buffer.resize(pixel_count * 3);
            for (size_t p = 0; p < pixel_count; ++p) {
                rgb_buffer[p * 3 + 0] = image.data()[p];
                rgb_buffer[p * 3 + 1] = image.data()[p];
                rgb_buffer[p * 3 + 2] = image.data()[p];
            }
            imported = WebPPictureImportRGB(&picture, rgb_buffer.data(), width * 3);
        } else if (image.c == 4) {
            imported = WebPPictureImportRGBA(&picture, image.data(), width * 4);
        } else {
            imported = WebPPictureImportRGB(&picture, image.data(), width * 3);
        }

        if (!imported) {
            fprintf(stderr, "Failed to import animated WebP frame %d.\n", i);
            WebPPictureFree(&picture);
            WebPAnimEncoderDelete(encoder);
            return -1;
        }

        int timestamp_ms = static_cast<int>(
            (static_cast<int64_t>(i) * 1000 + fps / 2) / fps);
        if (timestamp_ms <= last_timestamp_ms) {
            timestamp_ms = last_timestamp_ms + 1;
        }
        if (!WebPAnimEncoderAdd(encoder, &picture, timestamp_ms, &config)) {
            const char* error = WebPAnimEncoderGetError(encoder);
            fprintf(stderr, "Failed to encode animated WebP frame %d: %s\n",
                    i, error != nullptr ? error : "unknown error");
            WebPPictureFree(&picture);
            WebPAnimEncoderDelete(encoder);
            return -1;
        }
        WebPPictureFree(&picture);
        last_timestamp_ms = timestamp_ms;
    }

    int final_timestamp_ms = static_cast<int>(
        (static_cast<int64_t>(images.size()) * 1000 + fps / 2) / fps);
    if (final_timestamp_ms <= last_timestamp_ms) {
        final_timestamp_ms = last_timestamp_ms + 1;
    }
    if (!WebPAnimEncoderAdd(encoder, nullptr, final_timestamp_ms, nullptr)) {
        const char* error = WebPAnimEncoderGetError(encoder);
        fprintf(stderr, "Failed to finalize animated WebP frames: %s\n",
                error != nullptr ? error : "unknown error");
        WebPAnimEncoderDelete(encoder);
        return -1;
    }

    WebPData webp_data;
    WebPDataInit(&webp_data);
    if (!WebPAnimEncoderAssemble(encoder, &webp_data) ||
        webp_data.bytes == nullptr || webp_data.size == 0) {
        const char* error = WebPAnimEncoderGetError(encoder);
        fprintf(stderr, "Failed to assemble animated WebP: %s\n",
                error != nullptr ? error : "unknown error");
        WebPDataClear(&webp_data);
        WebPAnimEncoderDelete(encoder);
        return -1;
    }

    uint8_t* owned_data = static_cast<uint8_t*>(malloc(webp_data.size));
    if (owned_data == nullptr) {
        fprintf(stderr, "Failed to allocate animated WebP output buffer.\n");
        WebPDataClear(&webp_data);
        WebPAnimEncoderDelete(encoder);
        return -1;
    }
    memcpy(owned_data, webp_data.bytes, webp_data.size);
    *out_data = owned_data;
    *out_len  = webp_data.size;

    WebPDataClear(&webp_data);
    WebPAnimEncoderDelete(encoder);
    return 0;
}

// base64-encode the buffer of a malloc/free encoder helper; the buffer is
// always released here, and the result is empty on failure
static std::string encode_to_base64(int status, uint8_t* data, size_t len)
{
    std::string result;
    if (status == 0 && data != nullptr && len > 0) {
        result = kcpp_base64_encode(data, (unsigned int)len);
    }
    free(data);
    return result;
}

KcppImage KcppImage::from_b64(const std::string& b64)
{
    const std::vector<uint8_t> decoded = kcpp_base64_decode(b64);
    int w = 0, h = 0, c = 0;
    uint8_t* raw = stbi_load_from_memory(decoded.data(), decoded.size(), &w, &h, &c, 3);
    if (raw == nullptr) {
        // stbi has no webp support: fall back to the kcpp webp decoder
        raw = kcpp_decode_webp_from_memory(decoded.data(), decoded.size(), &w, &h, &c, 3);
    }
    if (raw == nullptr || w <= 0 || h <= 0) {
        stbi_image_free(raw);
        fprintf(stderr, "KcppImage::from_b64: failed to decode image\n");
        return KcppImage{};
    }
    // both decoders are asked for 3 channels (stbi also reports the channel
    // count of the file in c, which is not the count of the returned pixels)
    const uint32_t channels = 3;
    auto storage = std::make_shared<std::vector<uint8_t>>(
        raw, raw + (size_t)w * h * channels);
    stbi_image_free(raw);
    return KcppImage{(uint32_t)w, (uint32_t)h, channels,
                     std::shared_ptr<const uint8_t>(storage, storage->data())};
}

KcppImage KcppImage::from_tensor(const sd_tensor_t* tensor, int frame)
{
    if (tensor == nullptr) {
        return KcppImage{};
    }
    const size_t rank = sd_tensor_rank(tensor);
    if (rank != 3 && rank != 4) {
        return KcppImage{};
    }
    if (sd_tensor_type(tensor) != SD_TENSOR_U8) {
        return KcppImage{};
    }
    const int64_t C = sd_tensor_dim(tensor, 0);
    const int64_t W = sd_tensor_dim(tensor, 1);
    const int64_t H = sd_tensor_dim(tensor, 2);
    const int64_t T = (rank == 4) ? sd_tensor_dim(tensor, 3) : 1;
    if (C <= 0 || W <= 0 || H <= 0 || T <= 0 || frame < 0 || frame >= (int)T) {
        return KcppImage{};
    }
    const uint8_t* data = static_cast<const uint8_t*>(sd_tensor_data(tensor));
    if (data == nullptr) {
        return KcppImage{};
    }
    const uint32_t c = (uint32_t)C, w = (uint32_t)W, h = (uint32_t)H;
    const size_t plane = (size_t)w * h;
    const size_t frame_offset = (size_t)frame * plane * c;
    // the tensor buffer is interleaved HWC, same as our storage
    auto storage = std::make_shared<std::vector<uint8_t>>(
        data + frame_offset, data + frame_offset + plane * c);
    return KcppImage{w, h, c,
                     std::shared_ptr<const uint8_t>(storage, storage->data())};
}

// target dimensions for fit(max_dimension): unchanged when the image already
// fits (max_dimension 0 means "no limit")
static void fit_dims(uint32_t w, uint32_t h, uint32_t max_dimension,
                     uint32_t& tw, uint32_t& th)
{
    tw = w;
    th = h;
    if (max_dimension == 0 || (w <= max_dimension && h <= max_dimension)) {
        return;
    }
    // scale down so the long edge fits, preserving the aspect ratio
    if (w >= h) {
        tw = max_dimension;
        th = std::max(1u, static_cast<uint32_t>(
            static_cast<uint64_t>(h) * max_dimension / w));
    } else {
        th = max_dimension;
        tw = std::max(1u, static_cast<uint32_t>(
            static_cast<uint64_t>(w) * max_dimension / h));
    }
}

KcppImage KcppImage::make_owned(uint32_t w, uint32_t h, uint32_t c,
                                std::shared_ptr<std::vector<uint8_t>> storage)
{
    KcppImage img{w, h, c,
                  std::shared_ptr<const uint8_t>(storage, storage->data())};
    img.owned_px = std::move(storage);
    return img;
}

KcppImage KcppImage::fit(uint32_t max_dimension) const
{
    if (!valid()) {
        return KcppImage{};
    }
    uint32_t target_w, target_h;
    fit_dims(w, h, max_dimension, target_w, target_h);
    if (target_w == w && target_h == h) {
        return *this;
    }
    std::vector<uint8_t> pixels((size_t)target_w * target_h * c);
    if (!stbir_resize_uint8(data(), w, h, 0,
                            pixels.data(), target_w, target_h, 0, c)) {
        fprintf(stderr, "KcppImage::fit: stbir_resize failed\n");
        return KcppImage{};
    }
    auto storage = std::make_shared<std::vector<uint8_t>>(std::move(pixels));
    return KcppImage{target_w, target_h, c,
                     std::shared_ptr<const uint8_t>(storage, storage->data())};
}

KcppImage KcppImage::resize(uint32_t w, uint32_t h, uint32_t c) const
{
    if (!valid()) {
        return KcppImage{};
    }
    if (w == this->w && h == this->h && c == this->c) {
        return *this;
    }

    // center-crop to the target aspect
    uint32_t sw = this->w, sh = this->h;
    uint32_t sx = 0, sy = 0;
    const float dst_aspect = (float)w / (float)h;
    const float src_aspect = (float)sw / (float)sh;
    if (src_aspect > dst_aspect) {
        sw = (uint32_t)((float)sh * dst_aspect);
        sx = (this->w - sw) / 2;
    } else if (src_aspect < dst_aspect) {
        sh = (uint32_t)((float)sw / dst_aspect);
        sy = (this->h - sh) / 2;
    }

    // copy the cropped region, converting to the target channel count on the
    // way (so the conversion happens at the source resolution, as it did when
    // stb_image decoded directly at c channels)
    std::vector<uint8_t> source((size_t)sw * sh * c);
    for (uint32_t y = 0; y < sh; ++y) {
        if (!convert_pixels(px.get() + ((size_t)(sy + y) * this->w + sx) * this->c,
                            this->c, source.data() + (size_t)y * sw * c, c, sw)) {
            fprintf(stderr, "KcppImage::resize: unsupported %u -> %u channel conversion\n",
                    this->c, c);
            return KcppImage{};
        }
    }
    if (sw == w && sh == h) {
        auto storage = std::make_shared<std::vector<uint8_t>>(std::move(source));
        return KcppImage{w, h, c,
                         std::shared_ptr<const uint8_t>(storage, storage->data())};
    }

    auto out = std::make_shared<std::vector<uint8_t>>((size_t)w * h * c);
    if (!stbir_resize(source.data(), sw, sh, (int)(sw * c),
                      out->data(), w, h, (int)(w * c),
                      STBIR_TYPE_UINT8, (int)c, STBIR_ALPHA_CHANNEL_NONE, 0,
                      STBIR_EDGE_CLAMP, STBIR_EDGE_CLAMP,
                      STBIR_FILTER_BOX, STBIR_FILTER_BOX,
                      STBIR_COLORSPACE_SRGB, nullptr)) {
        fprintf(stderr, "KcppImage::resize: stbir_resize failed\n");
        return KcppImage{};
    }
    return KcppImage{w, h, c,
                     std::shared_ptr<const uint8_t>(out, out->data())};
}

bool KcppImage::convert_pixels(const uint8_t* src, uint32_t src_c,
                               uint8_t* dst, uint32_t dst_c, size_t count)
{
    if (src_c == dst_c) {
        std::memcpy(dst, src, count * dst_c);
        return true;
    }
    if (src_c < 1 || src_c > 4 || dst_c < 1 || dst_c > 4) {
        return false;
    }
    // 2-channel input (gray + alpha) has no meaningful conversion here
    if (src_c == 2) {
        return false;
    }
    for (size_t i = 0; i < count; ++i, src += src_c, dst += dst_c) {
        switch (dst_c) {
        case 1:
            // same luma as stb_image's own N -> 1 conversion
            dst[0] = src_c == 1 ? src[0]
                                : (uint8_t)(((src[0] * 77) + (src[1] * 150) + (src[2] * 29)) >> 8);
            break;
        case 3:
            dst[0] = src[0];
            dst[1] = src_c == 1 ? src[0] : src[1];
            dst[2] = src_c == 1 ? src[0] : src[2];
            break;
        case 4:
            dst[0] = src[0];
            dst[1] = src_c == 1 ? src[0] : src[1];
            dst[2] = src_c == 1 ? src[0] : src[2];
            dst[3] = src_c == 4 ? src[3] : 255;
            break;
        default:
            return false;
        }
    }
    return true;
}

KcppImage KcppImage::flipped_mask() const
{
    if (!valid() || c != 1) {
        return KcppImage{};
    }
    auto storage = std::make_shared<std::vector<uint8_t>>(
        px.get(), px.get() + size());
    for (uint8_t& b : *storage) {
        b = 255 - b;
    }
    return KcppImage{w, h, c,
                     std::shared_ptr<const uint8_t>(storage, storage->data())};
}

KcppImage KcppImage::solid(uint32_t w, uint32_t h, uint32_t c, uint8_t fill)
{
    auto storage = std::make_shared<std::vector<uint8_t>>((size_t)w * h * c, fill);
    return KcppImage{w, h, c,
                     std::shared_ptr<const uint8_t>(storage, storage->data())};
}

bool KcppImage::same_as(const KcppImage& other) const
{
    if (!valid() || !other.valid()) {
        return !valid() && !other.valid();
    }
    return w == other.w && h == other.h && c == other.c &&
           std::memcmp(data(), other.data(), size()) == 0;
}

std::string KcppImage::png_base64(const std::string& metadata) const
{
    if (!valid()) {
        return std::string();
    }
    int len = 0;
    unsigned char* png = stbi_write_png_to_mem(
        data(), 0, (int)w, (int)h, (int)c, &len,
        metadata.empty() ? nullptr : metadata.c_str());
    if (png == nullptr) {
        return std::string();
    }
    std::string result = kcpp_base64_encode(png, (unsigned int)len);
    free(png);
    return result;
}

KcppAudio KcppAudio::from_b64(const std::string& b64audio)
{
    if (b64audio.empty()) {
        return KcppAudio{};
    }
    const std::vector<uint8_t> decoded = kcpp_base64_decode(b64audio);
    std::vector<float> pcm;
    int sample_rate = 0;
    int channels = 0;
    if (!kcpp_decode_audio_file_from_buf(decoded.data(), decoded.size(),
                                         sample_rate, channels, pcm) ||
        sample_rate <= 0 || channels <= 0 || pcm.empty()) {
        fprintf(stderr, "KcppAudio::from_b64: failed to decode audio\n");
        return KcppAudio{};
    }
    // a partial trailing frame carries no usable sample: drop it, so the view's
    // sample_count * channels covers the whole buffer
    if (pcm.size() % (size_t)channels != 0) {
        pcm.resize(pcm.size() - pcm.size() % (size_t)channels);
    }
    auto storage = std::make_shared<std::vector<float>>(std::move(pcm));
    return KcppAudio{(uint32_t)sample_rate, (uint32_t)channels,
                     (uint64_t)storage->size(),
                     std::shared_ptr<const float>(storage, storage->data())};
}

KcppImages KcppImages::from_tensors(const sd_tensor_t* const* frames, int count,
                                    uint32_t max_dimension)
{
    KcppImages images;
    if (frames == nullptr || count <= 0) {
        return images;
    }
    for (int i = 0; i < count; ++i) {
        const KcppImage source = KcppImage::from_tensor(frames[i]);
        if (!source.valid()) {
            fprintf(stderr, "KcppImages::from_tensors: failed to copy frame %d\n", i);
            return KcppImages{};
        }
        images.push_back(source.fit(max_dimension));
    }
    return images;
}

void KcppImages::from_tensors(KcppImages& images,
                              const std::vector<std::shared_ptr<sd_tensor_t>>& frames,
                              uint32_t max_dimension)
{
    auto fail = [&images](size_t i) {
        fprintf(stderr, "KcppImages::from_tensors: failed to copy frame %zu\n", i);
        images.items_.clear();
    };
    size_t count = frames.size();
    if (count == 0) {
        images.items_.clear();
        return;
    }
    images.items_.resize(count);

    // one temporary pixel buffer serves all frames: it is filled, handed to
    // the slot, and receives the slot's old buffer in return, so a whole
    // call allocates a single new pixel buffer
    std::shared_ptr<std::vector<uint8_t>> tmp;
    for (size_t i = 0; i < count; ++i) {
        const sd_tensor_t* tensor = frames[i].get();
        const size_t rank = tensor != nullptr ? sd_tensor_rank(tensor) : 0;
        if (tensor == nullptr || (rank != 3 && rank != 4) ||
            sd_tensor_type(tensor) != SD_TENSOR_U8) {
            fail(i);
            return;
        }
        const int64_t C = sd_tensor_dim(tensor, 0);
        const int64_t W = sd_tensor_dim(tensor, 1);
        const int64_t H = sd_tensor_dim(tensor, 2);
        const int64_t T = (rank == 4) ? sd_tensor_dim(tensor, 3) : 1;
        if (C <= 0 || W <= 0 || H <= 0 || T <= 0) {
            fail(i);
            return;
        }
        const uint8_t* src = static_cast<const uint8_t*>(sd_tensor_data(tensor));
        if (src == nullptr) {
            fail(i);
            return;
        }
        // frame 0: the tensor data starts at the first pixel of the first
        // frame (a [C,W,H,T] video tensor is interleaved the same way, and
        // this version has no frame index — see KcppImage::from_tensor)
        const uint32_t c = (uint32_t)C, w = (uint32_t)W, h = (uint32_t)H;

        uint32_t target_w, target_h;
        fit_dims(w, h, max_dimension, target_w, target_h);

        if (tmp == nullptr) {
            tmp = std::make_shared<std::vector<uint8_t>>();
        }
        tmp->resize((size_t)target_w * target_h * c);
        bool ok;
        if (target_w == w && target_h == h) {
            std::memcpy(tmp->data(), src, tmp->size());
            ok = true;
        } else {
            ok = stbir_resize_uint8(src, w, h, 0,
                                    tmp->data(), target_w, target_h, 0, c);
        }
        if (!ok) {
            fail(i);
            return;
        }
        auto storage = std::move(tmp);
        // the slot's old buffer becomes the next temp (null for fresh slots)
        tmp = images.items_[i].owned_px;
        images.items_[i] = KcppImage::make_owned(target_w, target_h, c,
                                                 std::move(storage));
    }
}

std::string KcppImages::gif_base64(int fps) const
{
    uint8_t* data = nullptr;
    size_t len = 0;
    const int status = create_gif_buf_msf(*this, fps, &data, &len);
    return encode_to_base64(status, data, len);
}

std::string KcppImages::webp_base64(int fps) const
{
    uint8_t* data = nullptr;
    size_t len = 0;
    const int status = create_animated_webp_buf(*this, fps, &data, &len);
    return encode_to_base64(status, data, len);
}

std::string KcppImages::mjpg_avi_base64(int fps, int quality, const KcppAudio* audio) const
{
    // the AVI writer divides by the frame rate
    if (fps <= 0) {
        return std::string();
    }
    uint8_t* data = nullptr;
    size_t len = 0;
    const int status = create_mjpg_avi_membuf(*this, fps, quality, &data, &len, audio);
    return encode_to_base64(status, data, len);
}

void KcppResult::adopt(sd_result_t* result)
{
    if (result == nullptr) {
        reset();
        return;
    }
    auto state = std::make_shared<State>();
    state->result = result;
    state->kind = sd_result_get_kind(result);
    state->count = sd_result_get_image_count(result);
    state_ = std::move(state);
}

int KcppResult::fps() const
{
    if (!state_ || state_->kind != SD_RESULT_VIDEO) {
        return 0;
    }
    return sd_result_get_fps(state_->result);
}

// Individual frame access is intentional: sd_result_get_video() assembles a
// contiguous [C,W,H,T] tensor on first access (a full extra copy).
KcppImage KcppResult::image(size_t index) const
{
    if (!state_ || index >= state_->count) {
        return KcppImage{};
    }
    const sd_tensor_t* tensor = sd_result_get_image(state_->result, index);
    if (tensor == nullptr ||
        sd_tensor_type(tensor) != SD_TENSOR_U8 ||
        sd_tensor_rank(tensor) != 3) {
        return KcppImage{};
    }
    const int64_t c = sd_tensor_dim(tensor, 0);
    const int64_t w = sd_tensor_dim(tensor, 1);
    const int64_t h = sd_tensor_dim(tensor, 2);
    const auto* data = static_cast<const uint8_t*>(sd_tensor_data(tensor));
    if (data == nullptr || c <= 0 || w <= 0 || h <= 0) {
        return KcppImage{};
    }
    return KcppImage{(uint32_t)w, (uint32_t)h, (uint32_t)c,
                     std::shared_ptr<const uint8_t>(state_, data)};
}

KcppAudio KcppResult::audio() const
{
    if (!state_ || state_->kind != SD_RESULT_VIDEO) {
        return KcppAudio{};
    }
    const sd_audio_t* source = sd_result_get_audio(state_->result);
    if (source == nullptr || source->data == nullptr) {
        return KcppAudio{};
    }
    const sd_tensor_t* samples = source->data;
    if (sd_tensor_type(samples) != SD_TENSOR_F32 ||
        sd_tensor_rank(samples) != 2) {
        return KcppAudio{};
    }
    const int64_t channels = sd_tensor_dim(samples, 0);
    const int64_t sample_count = sd_tensor_dim(samples, 1);
    const auto* data = static_cast<const float*>(sd_tensor_data(samples));
    if (data == nullptr || channels <= 0 || sample_count <= 0) {
        return KcppAudio{};
    }
    // KcppAudio::sample_count counts all interleaved floats.
    return KcppAudio{(uint32_t)source->sample_rate,
                     (uint32_t)channels,
                     (uint64_t)channels * (uint64_t)sample_count,
                     std::shared_ptr<const float>(state_, data)};
}

const char* KcppResult::generation_info(size_t index) const
{
    if (!state_ || index >= state_->count) {
        return nullptr;
    }
    return sd_result_get_generation_info(state_->result, index);
}
