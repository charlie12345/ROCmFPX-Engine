#include "rocmfpx/vision.hpp"

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <fstream>

#ifdef ROCMFPX_HAS_PNG
#include <png.h>
#endif
#ifdef ROCMFPX_HAS_JPEG
#include <jpeglib.h>
#endif
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace rocmfpx {

uint64_t vision_fnv1a_64(const void * data, size_t nbytes) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint64_t) p[i];
        h *= 109951162811ull; // standard FNV-1a prime variant
    }
    return h;
}

namespace {

// Fast standards-compliant Base64 decoder (ignores ASCII whitespace)
bool base64_decode(const char * src, size_t len, std::vector<uint8_t> & out) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-2,-2,-1,-1,-2,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-3,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve((len * 3u) / 4u + 4u);
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < len; ++i) {
        const int8_t v = T[(uint8_t) src[i]];
        if (v == -2) continue; // whitespace
        if (v == -3) break;    // '=' padding
        if (v < 0) return false;
        acc = (acc << 6) | (uint32_t) v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t) ((acc >> bits) & 0xFFu));
        }
    }
    return !out.empty();
}

#ifdef ROCMFPX_HAS_PNG
struct PngMemReader {
    const uint8_t * data;
    size_t size;
    size_t pos;
};

void png_read_mem(png_structp png_ptr, png_bytep dst, png_size_t len) {
    auto * r = (PngMemReader *) png_get_io_ptr(png_ptr);
    if (!r || r->pos + len > r->size) {
        png_error(png_ptr, "PNG truncated");
        return;
    }
    std::memcpy(dst, r->data + r->pos, len);
    r->pos += len;
}

bool decode_png_mem(const uint8_t * data, size_t nbytes, VisionImageRGB & out, std::string & err) {
    png_structp png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png_ptr) { err = "png_create_read_struct failed"; return false; }
    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (!info_ptr) { png_destroy_read_struct(&png_ptr, nullptr, nullptr); err = "png_create_info_struct failed"; return false; }
    if (setjmp(png_jmpbuf(png_ptr))) {
        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
        err = "libpng decode error";
        return false;
    }
    PngMemReader mr{ data, nbytes, 0 };
    png_set_read_fn(png_ptr, &mr, png_read_mem);
    png_read_info(png_ptr, info_ptr);

    const png_uint_32 w = png_get_image_width(png_ptr, info_ptr);
    const png_uint_32 h = png_get_image_height(png_ptr, info_ptr);
    const int color_type = png_get_color_type(png_ptr, info_ptr);
    const int bit_depth  = png_get_bit_depth(png_ptr, info_ptr);
    if (w == 0 || h == 0 || w > 16384 || h > 16384) {
        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
        err = "PNG dimensions out of range";
        return false;
    }

    if (bit_depth == 16) png_set_strip_16(png_ptr);
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png_ptr);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png_ptr);
    if (png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png_ptr);
    if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(png_ptr);
    // Composite alpha against white background (matches PIL RGBA->RGB standard behavior on screenshots/diagrams)
    if (color_type & PNG_COLOR_MASK_ALPHA) {
        png_color_16 bg = { 0, 255, 255, 255, 255 };
        png_set_background(png_ptr, &bg, PNG_BACKGROUND_GAMMA_SCREEN, 0, 1.0);
    }
    png_read_update_info(png_ptr, info_ptr);

    out.width  = (int) w;
    out.height = (int) h;
    out.rgb.resize((size_t) w * (size_t) h * 3u);
    std::vector<png_bytep> rows((size_t) h);
    for (png_uint_32 y = 0; y < h; ++y) {
        rows[(size_t) y] = out.rgb.data() + (size_t) y * (size_t) w * 3u;
    }
    png_read_image(png_ptr, rows.data());
    png_read_end(png_ptr, nullptr);
    png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
    return true;
}
#endif

#ifdef ROCMFPX_HAS_JPEG
struct JpegErrMgr {
    jpeg_error_mgr pub;
    jmp_buf        setjmp_buf;
};

void jpeg_err_exit(j_common_ptr cinfo) {
    auto * mgr = (JpegErrMgr *) cinfo->err;
    longjmp(mgr->setjmp_buf, 1);
}

bool decode_jpeg_mem(const uint8_t * data, size_t nbytes, VisionImageRGB & out, std::string & err) {
    jpeg_decompress_struct cinfo{};
    JpegErrMgr jerr{};
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_err_exit;
    if (setjmp(jerr.setjmp_buf)) {
        jpeg_destroy_decompress(&cinfo);
        err = "libjpeg decode error";
        return false;
    }
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, data, (unsigned long) nbytes);
    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        jpeg_destroy_decompress(&cinfo);
        err = "invalid JPEG header";
        return false;
    }
    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);
    const int w = (int) cinfo.output_width;
    const int h = (int) cinfo.output_height;
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384 || cinfo.output_components != 3) {
        jpeg_destroy_decompress(&cinfo);
        err = "JPEG dimensions/components unsupported";
        return false;
    }
    out.width  = w;
    out.height = h;
    out.rgb.resize((size_t) w * (size_t) h * 3u);
    while ((int) cinfo.output_scanline < h) {
        JSAMPROW row = out.rgb.data() + (size_t) cinfo.output_scanline * (size_t) w * 3u;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return true;
}
#endif

#if !defined(_WIN32)
bool decode_webp_mem(const uint8_t * data, size_t nbytes, VisionImageRGB & out, std::string & err) {
    using WebPDecodeRGBFn = uint8_t * (*)(const uint8_t *, size_t, int *, int *);
    using WebPFreeFn      = void (*)(void *);
    static WebPDecodeRGBFn fn_dec = nullptr;
    static WebPFreeFn      fn_free = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        const char * libs[] = { "libwebp.so.7", "libwebp.so.6", "libwebp.so" };
        for (const char * name : libs) {
            void * h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (!h) continue;
            fn_dec  = (WebPDecodeRGBFn) dlsym(h, "WebPDecodeRGB");
            fn_free = (WebPFreeFn) dlsym(h, "WebPFree");
            if (fn_dec) break;
        }
    }
    if (!fn_dec) { err = "libwebp.so not available"; return false; }
    int w = 0, h = 0;
    uint8_t * rgb = fn_dec(data, nbytes, &w, &h);
    if (!rgb || w <= 0 || h <= 0 || w > 16384 || h > 16384) {
        if (rgb && fn_free) fn_free(rgb);
        err = "WebPDecodeRGB failed";
        return false;
    }
    out.width  = w;
    out.height = h;
    out.rgb.assign(rgb, rgb + (size_t) w * (size_t) h * 3u);
    if (fn_free) fn_free(rgb);
    return true;
}
#endif

// Uncompressed 24/32-bit BMP decoder (always available, zero deps)
bool decode_bmp_mem(const uint8_t * data, size_t nbytes, VisionImageRGB & out, std::string & err) {
    if (nbytes < 54 || data[0] != 'B' || data[1] != 'M') { err = "invalid BMP"; return false; }
    uint32_t pix_off = 0, comp = 0;
    int32_t w = 0, h = 0;
    uint16_t bpp = 0;
    std::memcpy(&pix_off, data + 10, 4);
    std::memcpy(&w,       data + 18, 4);
    std::memcpy(&h,       data + 22, 4);
    std::memcpy(&bpp,     data + 28, 2);
    std::memcpy(&comp,    data + 30, 4);
    const bool top_down = (h < 0);
    if (top_down) h = -h;
    if (comp != 0 || (bpp != 24 && bpp != 32) || w <= 0 || h <= 0 || w > 16384 || h > 16384) {
        err = "unsupported BMP format";
        return false;
    }
    const size_t stride = (((size_t) w * (size_t) bpp + 31u) / 32u) * 4u;
    if ((size_t) pix_off + stride * (size_t) h > nbytes) { err = "BMP truncated"; return false; }
    out.width  = w;
    out.height = h;
    out.rgb.resize((size_t) w * (size_t) h * 3u);
    const int step = bpp / 8;
    for (int y = 0; y < h; ++y) {
        const int sy = top_down ? y : (h - 1 - y);
        const uint8_t * src = data + pix_off + (size_t) sy * stride;
        uint8_t * dst = out.rgb.data() + (size_t) y * (size_t) w * 3u;
        for (int x = 0; x < w; ++x) {
            dst[x * 3 + 0] = src[x * step + 2];
            dst[x * 3 + 1] = src[x * step + 1];
            dst[x * 3 + 2] = src[x * step + 0];
        }
    }
    return true;
}

// Catmull-Rom / Keys bicubic filter (a = -0.5, identical to PIL Image.Resampling.BICUBIC)
static inline float bicubic_weight(float x) {
    x = std::fabs(x);
    if (x < 1.0f) {
        return ((1.5f * x - 2.5f) * x) * x + 1.0f;
    }
    if (x < 2.0f) {
        return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    }
    return 0.0f;
}

// Exact PIL/torchvision separable 2-pass antialiased bicubic resize on RGB FP32 [0..255]
void resize_rgb_bicubic(const uint8_t * src, int sh, int sw,
                        std::vector<float> & dst, int dh, int dw) {
    // Pass 1: horizontal (sh x sw) -> tmp (sh x dw)
    std::vector<float> tmp((size_t) sh * (size_t) dw * 3u, 0.0f);
    {
        const float scale = (float) sw / (float) dw;
        const float fscale = std::max(1.0f, scale);
        const float support = 2.0f * fscale;
        const float inv_fs = 1.0f / fscale;
        std::vector<int> k_lo((size_t) dw), k_hi((size_t) dw);
        std::vector<std::vector<float>> kw((size_t) dw);
        for (int x = 0; x < dw; ++x) {
            const float center = ((float) x + 0.5f) * scale;
            const int lo = std::max(0, (int) std::floor(center - support));
            const int hi = std::min(sw - 1, (int) std::ceil(center + support));
            k_lo[(size_t) x] = lo;
            k_hi[(size_t) x] = hi;
            auto & w = kw[(size_t) x];
            w.resize((size_t) (hi - lo + 1));
            float sum = 0.0f;
            for (int sx = lo; sx <= hi; ++sx) {
                const float wt = bicubic_weight(((float) sx + 0.5f - center) * inv_fs);
                w[(size_t) (sx - lo)] = wt;
                sum += wt;
            }
            const float inv = (sum != 0.0f) ? (1.0f / sum) : 0.0f;
            for (float & wt : w) wt *= inv;
        }
        for (int y = 0; y < sh; ++y) {
            const uint8_t * srow = src + (size_t) y * (size_t) sw * 3u;
            float * drow = tmp.data() + (size_t) y * (size_t) dw * 3u;
            for (int x = 0; x < dw; ++x) {
                const int lo = k_lo[(size_t) x], hi = k_hi[(size_t) x];
                const auto & w = kw[(size_t) x];
                float r = 0.0f, g = 0.0f, b = 0.0f;
                for (int sx = lo; sx <= hi; ++sx) {
                    const float wt = w[(size_t) (sx - lo)];
                    r += wt * (float) srow[sx * 3 + 0];
                    g += wt * (float) srow[sx * 3 + 1];
                    b += wt * (float) srow[sx * 3 + 2];
                }
                drow[x * 3 + 0] = r;
                drow[x * 3 + 1] = g;
                drow[x * 3 + 2] = b;
            }
        }
    }

    // Pass 2: vertical (sh x dw) -> dst (dh x dw), clamped to [0..255] matching PIL uint8 output
    dst.assign((size_t) dh * (size_t) dw * 3u, 0.0f);
    {
        const float scale = (float) sh / (float) dh;
        const float fscale = std::max(1.0f, scale);
        const float support = 2.0f * fscale;
        const float inv_fs = 1.0f / fscale;
        for (int y = 0; y < dh; ++y) {
            const float center = ((float) y + 0.5f) * scale;
            const int lo = std::max(0, (int) std::floor(center - support));
            const int hi = std::min(sh - 1, (int) std::ceil(center + support));
            std::vector<float> w((size_t) (hi - lo + 1));
            float sum = 0.0f;
            for (int sy = lo; sy <= hi; ++sy) {
                const float wt = bicubic_weight(((float) sy + 0.5f - center) * inv_fs);
                w[(size_t) (sy - lo)] = wt;
                sum += wt;
            }
            const float inv = (sum != 0.0f) ? (1.0f / sum) : 0.0f;
            for (float & wt : w) wt *= inv;

            float * drow = dst.data() + (size_t) y * (size_t) dw * 3u;
            for (int x = 0; x < dw; ++x) {
                float r = 0.0f, g = 0.0f, b = 0.0f;
                for (int sy = lo; sy <= hi; ++sy) {
                    const float wt = w[(size_t) (sy - lo)];
                    const float * s = tmp.data() + ((size_t) sy * (size_t) dw + (size_t) x) * 3u;
                    r += wt * s[0];
                    g += wt * s[1];
                    b += wt * s[2];
                }
                drow[x * 3 + 0] = std::clamp(r, 0.0f, 255.0f);
                drow[x * 3 + 1] = std::clamp(g, 0.0f, 255.0f);
                drow[x * 3 + 2] = std::clamp(b, 0.0f, 255.0f);
            }
        }
    }
}

} // namespace

bool decode_image_bytes(const uint8_t * data, size_t nbytes, VisionImageRGB & out, std::string & err) {
    if (!data || nbytes < 12) { err = "image payload too small"; return false; }
    out.hash = vision_fnv1a_64(data, nbytes);

    // PNG signature: 89 50 4E 47 0D 0A 1A 0A
    if (data[0] == 0x89 && data[1] == 0x50 && data[2] == 0x4E && data[3] == 0x47) {
#ifdef ROCMFPX_HAS_PNG
        return decode_png_mem(data, nbytes, out, err);
#else
        err = "PNG support not compiled in";
        return false;
#endif
    }
    // JPEG SOI: FF D8
    if (data[0] == 0xFF && data[1] == 0xD8) {
#ifdef ROCMFPX_HAS_JPEG
        return decode_jpeg_mem(data, nbytes, out, err);
#else
        err = "JPEG support not compiled in";
        return false;
#endif
    }
    // WebP: "RIFF" .... "WEBP"
    if (data[0] == 'R' && data[1] == 'I' && data[2] == 'F' && data[3] == 'F' &&
        data[8] == 'W' && data[9] == 'E' && data[10] == 'B' && data[11] == 'P') {
#if !defined(_WIN32)
        return decode_webp_mem(data, nbytes, out, err);
#else
        err = "WebP support not available on Windows";
        return false;
#endif
    }
    // BMP: "BM"
    if (data[0] == 'B' && data[1] == 'M') {
        return decode_bmp_mem(data, nbytes, out, err);
    }
    err = "unrecognized image format (supported: PNG, JPEG, WebP, BMP)";
    return false;
}

bool decode_image_url(const std::string & url, VisionImageRGB & out, std::string & err) {
    if (url.empty()) { err = "empty image_url"; return false; }

    // 1. data:image/...;base64,<payload>
    if (url.rfind("data:", 0) == 0) {
        const size_t comma = url.find(',');
        if (comma == std::string::npos) { err = "malformed data: URI"; return false; }
        std::vector<uint8_t> raw;
        if (!base64_decode(url.data() + comma + 1, url.size() - (comma + 1), raw)) {
            err = "base64 decode failed";
            return false;
        }
        return decode_image_bytes(raw.data(), raw.size(), out, err);
    }

    // 2. Local file:// path
    if (url.rfind("file://", 0) == 0) {
        const std::string fpath = url.substr(7);
        std::ifstream f(fpath, std::ios::binary);
        if (!f) { err = "cannot open file: " + fpath; return false; }
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        return decode_image_bytes(raw.data(), raw.size(), out, err);
    }

    // 3. Raw base64 string (e.g. Anthropic source.data)
    if (url.rfind("http://", 0) != 0 && url.rfind("https://", 0) != 0) {
        std::vector<uint8_t> raw;
        if (base64_decode(url.data(), url.size(), raw)) {
            return decode_image_bytes(raw.data(), raw.size(), out, err);
        }
    }

    err = "remote http(s) image URLs not fetched by server (send data:image/...;base64,...)";
    return false;
}

void ling33_smart_resize(int height, int width, int factor, int min_pixels, int max_pixels,
                         int & out_h, int & out_w) {
    int h_bar = std::max(factor, (int) std::llround((double) height / (double) factor) * factor);
    int w_bar = std::max(factor, (int) std::llround((double) width  / (double) factor) * factor);
    const int64_t area = (int64_t) h_bar * (int64_t) w_bar;
    if (area > (int64_t) max_pixels) {
        const double beta = std::sqrt(((double) height * (double) width) / (double) max_pixels);
        h_bar = std::max(factor, (int) std::floor((double) height / beta / (double) factor) * factor);
        w_bar = std::max(factor, (int) std::floor((double) width  / beta / (double) factor) * factor);
    } else if (area < (int64_t) min_pixels) {
        const double beta = std::sqrt((double) min_pixels / ((double) height * (double) width));
        h_bar = std::max(factor, (int) std::ceil((double) height * beta / (double) factor) * factor);
        w_bar = std::max(factor, (int) std::ceil((double) width  * beta / (double) factor) * factor);
    }
    out_h = h_bar;
    out_w = w_bar;
}

bool preprocess_ling33_image(const VisionImageRGB & img, int min_pixels, int max_pixels,
                             VisionPatches & out, std::string & err) {
    if (img.width <= 0 || img.height <= 0 || img.rgb.size() < (size_t) img.width * (size_t) img.height * 3u) {
        err = "invalid RGB image";
        return false;
    }
    const double ar = (double) std::max(img.width, img.height) / (double) std::min(img.width, img.height);
    if (ar > 200.0) {
        err = "image aspect ratio exceeds 200:1";
        return false;
    }

    constexpr int P = 16; // patch_size
    constexpr int M = 2;  // spatial_merge_size
    constexpr int T = 2;  // temporal_patch_size
    int rh = 0, rw = 0;
    ling33_smart_resize(img.height, img.width, P * M, min_pixels, max_pixels, rh, rw);

    std::vector<float> rgb_f32;
    if (rh == img.height && rw == img.width) {
        rgb_f32.resize((size_t) rh * (size_t) rw * 3u);
        for (size_t i = 0; i < rgb_f32.size(); ++i) rgb_f32[i] = (float) img.rgb[i];
    } else {
        resize_rgb_bicubic(img.rgb.data(), img.height, img.width, rgb_f32, rh, rw);
    }

    // OpenAI CLIP normalization (exact preprocessor_config.json constants)
    constexpr float kMean[3] = { 0.48145466f, 0.4578275f,  0.40821073f };
    constexpr float kStd[3]  = { 0.26862954f, 0.26130258f, 0.27577711f };
    constexpr float kInv255  = 1.0f / 255.0f;
    for (size_t i = 0; i < (size_t) rh * (size_t) rw; ++i) {
        rgb_f32[i * 3 + 0] = (rgb_f32[i * 3 + 0] * kInv255 - kMean[0]) / kStd[0];
        rgb_f32[i * 3 + 1] = (rgb_f32[i * 3 + 1] * kInv255 - kMean[1]) / kStd[1];
        rgb_f32[i * 3 + 2] = (rgb_f32[i * 3 + 2] * kInv255 - kMean[2]) / kStd[2];
    }

    const int gh = rh / P;
    const int gw = rw / P;
    const int gh_m = gh / M;
    const int gw_m = gw / M;
    const int n_patches = gh * gw;
    constexpr int PATCH_DIM = 3 * T * P * P; // 1536

    out.grid_t       = 1;
    out.grid_h       = gh;
    out.grid_w       = gw;
    out.n_patches    = n_patches;
    out.n_vis_tokens = n_patches / (M * M);
    out.hash         = img.hash;
    out.patches.resize((size_t) n_patches * (size_t) PATCH_DIM);

    // Exact BailingMM2ImageProcessor permutation:
    // outer: (gh_m, gw_m, mh, mw)
    // inner: (c in 0..2, tp in 0..1 [duplicated], py in 0..15, px in 0..15)
    int p_idx = 0;
    for (int gy = 0; gy < gh_m; ++gy) {
        for (int gx = 0; gx < gw_m; ++gx) {
            for (int my = 0; my < M; ++my) {
                for (int mx = 0; mx < M; ++mx) {
                    float * dst = out.patches.data() + (size_t) p_idx * (size_t) PATCH_DIM;
                    const int y0 = (gy * M + my) * P;
                    const int x0 = (gx * M + mx) * P;
                    for (int c = 0; c < 3; ++c) {
                        for (int py = 0; py < P; ++py) {
                            const int sy = y0 + py;
                            for (int px = 0; px < P; ++px) {
                                const int sx = x0 + px;
                                const float val = rgb_f32[((size_t) sy * (size_t) rw + (size_t) sx) * 3u + (size_t) c];
                                // Both temporal frames tp=0 and tp=1 carry identical pixels for a still image
                                dst[((c * T + 0) * P + py) * P + px] = val;
                                dst[((c * T + 1) * P + py) * P + px] = val;
                            }
                        }
                    }
                    ++p_idx;
                }
            }
        }
    }
    return true;
}

void compute_ling33_mrope_tables(int total_prompt_len,
                                 const std::vector<VisionPromptSpan> & spans,
                                 double rope_theta,
                                 std::vector<float> & out_cos,
                                 std::vector<float> & out_sin,
                                 int & out_rope_delta) {
    constexpr int HALF = 32; // qk_rope_head_dim / 2 = 64 / 2 = 32
    // Exact config.json mrope_section = [8, 12, 12] -> apply_video_rope section = [24, 8, 24, 8]:
    //   d in [0..23]: even d -> height (row 1), odd d -> width (row 2)
    //   d in [24..31]: temporal (row 0)
    constexpr int HW_END = 24;

    std::vector<double> inv_freq(HALF);
    for (int d = 0; d < HALF; ++d) {
        inv_freq[(size_t) d] = 1.0 / std::pow(rope_theta, (double) (2 * d) / 64.0);
    }

    std::vector<int> pos_t((size_t) total_prompt_len, 0);
    std::vector<int> pos_h((size_t) total_prompt_len, 0);
    std::vector<int> pos_w((size_t) total_prompt_len, 0);

    int st = 0;
    int max_t = -1;
    for (const auto & sp : spans) {
        const int ed = std::clamp(sp.start_pos, st, total_prompt_len);
        const int text_len = ed - st;
        const int st_idx = max_t + 1;
        for (int p = 0; p < text_len; ++p) {
            const int v = st_idx + p;
            pos_t[(size_t) (st + p)] = v;
            pos_h[(size_t) (st + p)] = v;
            pos_w[(size_t) (st + p)] = v;
        }
        const int llm_t = std::max(1, sp.grid_t);
        const int llm_h = std::max(1, sp.grid_h / 2);
        const int llm_w = std::max(1, sp.grid_w / 2);
        const int h_half = (llm_h - 1) / 2;
        const int w_half = (llm_w - 1) / 2;
        int k = 0;
        for (int gt = 0; gt < llm_t; ++gt) {
            const int tv = gt * 2 + text_len + st_idx;
            for (int gh = 0; gh < llm_h; ++gh) {
                for (int gw = 0; gw < llm_w; ++gw) {
                    if (ed + k < total_prompt_len) {
                        pos_t[(size_t) (ed + k)] = tv;
                        pos_h[(size_t) (ed + k)] = gh - h_half + tv;
                        pos_w[(size_t) (ed + k)] = gw - w_half + tv;
                    }
                    ++k;
                }
            }
        }
        max_t = (llm_t - 1) * 2 + text_len + st_idx;
        st = std::min(total_prompt_len, ed + sp.n_tokens);
    }
    if (st < total_prompt_len) {
        const int st_idx = max_t + 1;
        const int rem = total_prompt_len - st;
        for (int p = 0; p < rem; ++p) {
            const int v = st_idx + p;
            pos_t[(size_t) (st + p)] = v;
            pos_h[(size_t) (st + p)] = v;
            pos_w[(size_t) (st + p)] = v;
        }
        max_t = st_idx + rem - 1;
    }

    out_rope_delta = (total_prompt_len > 0) ? ((max_t + 1) - total_prompt_len) : 0;
    out_cos.resize((size_t) total_prompt_len * (size_t) HALF);
    out_sin.resize((size_t) total_prompt_len * (size_t) HALF);
    for (int p = 0; p < total_prompt_len; ++p) {
        const double pt = (double) pos_t[(size_t) p];
        const double ph = (double) pos_h[(size_t) p];
        const double pw = (double) pos_w[(size_t) p];
        for (int d = 0; d < HALF; ++d) {
            const double coord = (d < HW_END) ? ((d & 1) == 0 ? ph : pw) : pt;
            const double ang = coord * inv_freq[(size_t) d];
            out_cos[(size_t) p * (size_t) HALF + (size_t) d] = (float) std::cos(ang);
            out_sin[(size_t) p * (size_t) HALF + (size_t) d] = (float) std::sin(ang);
        }
    }
}

} // namespace rocmfpx
