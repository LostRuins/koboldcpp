// kcpp_media.h — read-only media over shared storage (pixels, audio
// samples) for the sdcpp boundary. Owned by Koboldcpp.
//
// A KcppImage owns its pixels (HWC, interleaved uint8) and a KcppAudio owns
// its samples (interleaved float) through a shared_ptr. Both hand out plain
// interleaved buffers for the sdcpp boundary (the [C,W,H]/[C,N] tensor shape
// of the library's sd_tensor_t handles is metadata only — the library reads
// the buffer as an interleaved sd::Image/sd::Audio), and from_tensor copies
// sdcpp result tensors back. Operations are read-only: derived media
// (resize, fit, flipped_mask) are new objects and never mutate their source.
// The one controlled exception is the in-place KcppImages::from_tensors, which
// rewrites a list's frames by recycling the frames' old pixel buffers (a
// slot's old buffer is refilled for a later slot of the same call). A list
// must therefore not be copied across such a call: the copy's frames alias
// the buffers that get refilled. Copies made and used between calls (the
// usual case, e.g. an encoder invoked from the consumer thread) are fine.
// Borrowed views keep their owner alive through the shared_ptr, so they
// remain valid as long as the media object itself.
//
// The media encoders live here too (PNG base64, animated GIF/WebP, MJPG AVI),
// so the rest of the sdcpp boundary only deals with encoded strings.
//
// An image is either null (w/h/c == 0, px == nullptr — the default state and
// the result of a failed decode) or valid (w,h,c > 0, px non-null with
// size() == w*h*c). An audio is null the same way (sample_rate/channels == 0,
// samples == nullptr) or valid (both > 0, sample_count non-empty and a
// multiple of channels).

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "stable-diffusion.h"

struct KcppImage {
    uint32_t w = 0, h = 0, c = 0;
    // HWC, interleaved. Non-owning views alias the owner through the
    // shared_ptr's control block.
    std::shared_ptr<const uint8_t> px;
    // set by make_owned (and shared by copies of the image): this image owns
    // its pixels in a buffer that px aliases; the in-place
    // KcppImages::from_tensors swaps these buffers between frames; null for
    // borrowed or externally-owned views
    std::shared_ptr<std::vector<uint8_t>> owned_px;

    bool valid() const { return w > 0 && h > 0 && c > 0 && px != nullptr; }
    const uint8_t* data() const { return px.get(); }
    size_t size() const { return (size_t)w * h * c; }

    // decode only (always 3 channels, any source channel count), no fit;
    // null image on failure
    static KcppImage from_b64(const std::string& b64);

    // copy of a U8 [C,W,H] image tensor, or of frame `frame` of a U8 [C,W,H,T]
    // video tensor; null image on an invalid source
    static KcppImage from_tensor(const sd_tensor_t* tensor, int frame = 0);

    // a view over owned pixel storage (px aliases storage->data()); used by
    // the in-place KcppImages::from_tensors, which swaps these buffers
    // between frames
    static KcppImage make_owned(uint32_t w, uint32_t h, uint32_t c,
                                std::shared_ptr<std::vector<uint8_t>> storage);

    // center-crop to the target aspect, resize to exact w/h, convert to c
    // channels; short-circuits when the target already matches; null image
    // on failure
    KcppImage resize(uint32_t w, uint32_t h, uint32_t c) const;

    // scale down so the long edge fits in max_dimension, preserving the
    // aspect ratio (0 = no limit); already-fitting images are returned
    // unchanged; null image on failure
    KcppImage fit(uint32_t max_dimension) const;

    // per-pixel inversion (255 - v); 1-channel images only
    KcppImage flipped_mask() const;

    // fill all channels with fill
    static KcppImage solid(uint32_t w, uint32_t h, uint32_t c, uint8_t fill);

    // true when dimensions and pixel content match (two null images match)
    bool same_as(const KcppImage& other) const;

    // base64 of the PNG encoding of the pixels; `metadata` is stored as the
    // PNG's text chunk (empty: none); empty string on failure
    std::string png_base64(const std::string& metadata = "") const;

    // copy count pixels, converting between channel counts (the vendored
    // stb_image_resize only handles a single channel count); false when the
    // conversion is unsupported
    static bool convert_pixels(const uint8_t* src, uint32_t src_c,
                               uint8_t* dst, uint32_t dst_c, size_t count);
};

// a list of KcppImages (e.g. reference images, preview frames)
struct KcppAudio;

struct KcppImages {
    // copies of U8 [C,W,H] image tensors (or of video-tensor frames); with
    // max_dimension > 0, frames longer than it are scaled down to fit it,
    // preserving the aspect ratio. Empty on a null/count <= 0 source or a
    // failed frame resize.
    static KcppImages from_tensors(const sd_tensor_t* const* frames, int count,
                                   uint32_t max_dimension = 0);

    // in-place version of the above: rewrites `images` with the frame copies
    // by recycling pixel buffers; one temporary buffer circulates through the
    // loop (a slot's old buffer becomes the next temp), so a whole call
    // allocates a single new pixel buffer; every frame is owned after the
    // call. The list must not be copied across the call (see the file note).
    static void from_tensors(KcppImages& images,
                             const std::vector<std::shared_ptr<sd_tensor_t>>& frames,
                             uint32_t max_dimension = 0);

    bool empty() const { return items_.empty(); }
    size_t size() const { return items_.size(); }
    const KcppImage& at(size_t i) const { return items_[i]; }
    const KcppImage& operator[](size_t i) const { return items_[i]; }
    void push_back(const KcppImage& img) { items_.push_back(img); }
    void clear() { items_.clear(); }

    // animated encoders: base64 of the encoded file; empty on failure (the
    // frames must be non-empty, valid and of the same size)
    std::string gif_base64(int fps) const;
    std::string webp_base64(int fps) const;
    std::string mjpg_avi_base64(int fps, int quality,
                                const KcppAudio* audio = nullptr) const;

private:
    std::vector<KcppImage> items_;
};

// an audio track: interleaved float PCM plus sample-rate/channel metadata
struct KcppAudio {
    uint32_t sample_rate = 0, channels = 0;
    uint64_t sample_count = 0;                           // total interleaved floats
    std::shared_ptr<const float> samples;                // interleaved

    bool valid() const {
        return sample_rate > 0 && channels > 0 && samples != nullptr &&
               sample_count > 0 && sample_count % channels == 0;
    }
    const float* data() const { return samples.get(); }
    size_t size() const { return (size_t)sample_count; }

    // base64 audio file (any format the kcpp decoder reads) at its natural
    // rate/channels, no resampling; null audio on failure
    static KcppAudio from_b64(const std::string& b64audio);
};

// a list of KcppAudios (e.g. reference audios)
struct KcppAudios {
    bool empty() const { return items_.empty(); }
    size_t size() const { return items_.size(); }
    const KcppAudio& at(size_t i) const { return items_[i]; }
    const KcppAudio& operator[](size_t i) const { return items_[i]; }
    void push_back(const KcppAudio& audio) { items_.push_back(audio); }
    void clear() { items_.clear(); }

private:
    std::vector<KcppAudio> items_;
};

// owner for one sdcpp generation result. It keeps the result alive and frees it
// with sd_result_free(); image()/audio() hand out borrowed views that keep this
// owner alive through their shared_ptr. A copied KcppResult shares the same
// result.
class KcppResult {
public:
    KcppResult() = default;

    // take ownership of an image or video result (null resets to empty)
    void adopt(sd_result_t* result);
    void reset() { state_.reset(); }

    bool valid() const { return state_ != nullptr; }
    size_t size() const { return state_ ? state_->count : 0; }
    int fps() const;

    // borrowed view of one frame; null when the index is out of range
    KcppImage image(size_t index) const;
    // borrowed view of the optional audio track; null audio when absent
    KcppAudio audio() const;
    // the library's generation info for this frame
    const char* generation_info(size_t index) const;

private:
    struct State {
        sd_result_t* result = nullptr;
        sd_result_kind_t kind = SD_RESULT_INVALID;
        size_t count = 0;

        ~State() {
            sd_result_free(result);
        }
    };

    std::shared_ptr<State> state_;
};
