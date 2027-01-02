/* GeoPipe C++ 性能算子内核
 *
 * 仅依赖 C++17 标准库，通过 C ABI 导出，供 Python ctypes 调用。
 * 语义与 app/tools.py 中的 numpy 实现逐项对齐（边界、分位插值、截断取整）。
 * 编译：MSVC /O2 /LD、g++ -O3 -shared -fPIC 或 clang++ -O3 -shared -fPIC
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#define GEO_EXPORT extern "C" __declspec(dllexport)
#else
#define GEO_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int MAX_PIXELS = 20000000;

inline uint8_t clip_u8(double v) {
    if (v <= 0.0) return 0;
    if (v >= 255.0) return 255;
    return static_cast<uint8_t>(v);  // 与 numpy astype(uint8) 一致：向零截断
}

inline bool valid_shape(int h, int w, int channels = 1) {
    return h > 0 && w > 0 && channels >= 1 && channels <= 4 &&
           static_cast<int64_t>(h) * w * channels <= MAX_PIXELS;
}

// 与 numpy.percentile 默认 method="linear" 对齐
double percentile(std::vector<double>& values, double p) {
    if (values.empty()) return 0.0;
    p = std::max(0.0, std::min(100.0, p));
    const double pos = (static_cast<double>(values.size()) - 1.0) * p / 100.0;
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    if (lo == hi) {
        std::nth_element(values.begin(), values.begin() + lo, values.end());
        return values[lo];
    }
    std::nth_element(values.begin(), values.begin() + lo, values.end());
    const double a = values[lo];
    std::nth_element(values.begin() + lo + 1, values.begin() + hi, values.end());
    const double b = values[hi];
    return a + (b - a) * (pos - static_cast<double>(lo));
}

// 分离式方窗均值滤波，edge 填充；与 _box_blur 的 np.pad(mode="edge") 一致
void box_blur_double(const double* src, int h, int w, int k, std::vector<double>& out) {
    k = std::max(3, std::min(9, k | 1));
    const int pad = k / 2;
    std::vector<double> tmp(static_cast<size_t>(h) * w);
    out.resize(static_cast<size_t>(h) * w);

    for (int y = 0; y < h; ++y) {
        const double* row = src + static_cast<size_t>(y) * w;
        double sum = 0.0;
        for (int dx = -pad; dx <= pad; ++dx) {
            sum += row[std::max(0, std::min(w - 1, dx))];
        }
        for (int x = 0; x < w; ++x) {
            tmp[static_cast<size_t>(y) * w + x] = sum;
            sum += row[std::min(w - 1, x + pad + 1)] - row[std::max(0, x - pad)];
        }
    }
    // 纵向：按行推进 + 逐列累加器。旧版按列步进访问（tmp[y*w+x]，每次跨一行）
    // 缓存命中率极差；改为每行整行顺序读写，每列仅维护一个滑动窗口和。
    // 每列的累加顺序与旧版逐点滑窗完全一致，浮点结果逐位相同。
    std::vector<double> col(static_cast<size_t>(w), 0.0);
    for (int x = 0; x < w; ++x) {
        double sum = 0.0;
        for (int dy = -pad; dy <= pad; ++dy) {
            sum += tmp[static_cast<size_t>(std::max(0, std::min(h - 1, dy))) * w + x];
        }
        col[x] = sum;
    }
    for (int y = 0; y < h; ++y) {
        double* orow = &out[static_cast<size_t>(y) * w];
        for (int x = 0; x < w; ++x) {
            orow[x] = col[x] / (k * k);
        }
        const double* arow = &tmp[static_cast<size_t>(std::min(h - 1, y + pad + 1)) * w];
        const double* srow = &tmp[static_cast<size_t>(std::max(0, y - pad)) * w];
        for (int x = 0; x < w; ++x) {
            col[x] += arow[x] - srow[x];
        }
    }
}

// 二值方窗膨胀 / 腐蚀，边界外视为 false；与 _morph_binary 的 constant=False 一致
// 方窗可分离，且二值窗口内 1 的个数可用 O(1) 滑动计数维护
void morph_pass(const uint8_t* src, int h, int w, int k, bool dilate, uint8_t* dst) {
    k = std::max(3, std::min(9, k | 1));
    const int pad = k / 2;
    std::vector<uint8_t> tmp(static_cast<size_t>(h) * w, 0);
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = src + static_cast<size_t>(y) * w;
        int cnt = 0;
        for (int dx = -pad; dx <= pad; ++dx) {
            if (dx >= 0 && dx < w) cnt += row[dx];
        }
        for (int x = 0; x < w; ++x) {
            tmp[static_cast<size_t>(y) * w + x] = static_cast<uint8_t>(dilate ? (cnt > 0) : (cnt == k));
            const int add = x + pad + 1, rem = x - pad;
            if (add < w) cnt += row[add];
            if (rem >= 0) cnt -= row[rem];
        }
    }
    for (int x = 0; x < w; ++x) {
        int cnt = 0;
        for (int dy = -pad; dy <= pad; ++dy) {
            if (dy >= 0 && dy < h) cnt += tmp[static_cast<size_t>(dy) * w + x];
        }
        for (int y = 0; y < h; ++y) {
            dst[static_cast<size_t>(y) * w + x] = static_cast<uint8_t>(dilate ? (cnt > 0) : (cnt == k));
            const int add = y + pad + 1, rem = y - pad;
            if (add < h) cnt += tmp[static_cast<size_t>(add) * w + x];
            if (rem >= 0) cnt -= tmp[static_cast<size_t>(rem) * w + x];
        }
    }
}

void morph_binary(const uint8_t* bin, int h, int w, int op, int k, uint8_t* out) {
    const size_t n = static_cast<size_t>(h) * w;
    std::vector<uint8_t> a(n), b(n);
    if (op == 0) {  // dilate
        morph_pass(bin, h, w, k, true, out);
    } else if (op == 1) {  // erode
        morph_pass(bin, h, w, k, false, out);
    } else if (op == 2) {  // open: dilate -> erode
        morph_pass(bin, h, w, k, true, a.data());
        morph_pass(a.data(), h, w, k, false, out);
    } else if (op == 3) {  // close: erode -> dilate
        morph_pass(bin, h, w, k, false, a.data());
        morph_pass(a.data(), h, w, k, true, out);
    }
}

struct Blob {
    double area;
    double x0, y0, x1, y1;
    double cx, cy;
};

}  // namespace

GEO_EXPORT int geo_version(char* buf, int cap) {
    const char* v = "geopipe-cpp-1.0.0";
    if (!buf || cap <= 0) return -1;
    int n = std::min(cap - 1, static_cast<int>(std::strlen(v)));
    std::memcpy(buf, v, n);
    buf[n] = '\0';
    return 0;
}

GEO_EXPORT int geo_stats(const double* gray, int h, int w, double* metrics, int* hist16) {
    if (!valid_shape(h, w) || !gray || !metrics || !hist16) return -1;
    const size_t n = static_cast<size_t>(h) * w;
    double sum = 0.0, sum2 = 0.0;
    int mn = 255, mx = 0, dark = 0, bright = 0;
    for (int i = 0; i < 16; ++i) hist16[i] = 0;
    for (size_t i = 0; i < n; ++i) {
        const double gv = gray[i];
        const int v = std::max(0, std::min(255, static_cast<int>(std::floor(gv))));
        sum += gv;
        sum2 += gv * gv;
        mn = std::min(mn, v);
        mx = std::max(mx, v);
        if (gv < 32) ++dark;
        if (gv > 224) ++bright;
        ++hist16[v >> 4];
    }
    const double mean = sum / static_cast<double>(n);
    const double var = std::max(0.0, sum2 / static_cast<double>(n) - mean * mean);
    metrics[0] = mean;
    metrics[1] = std::sqrt(var);
    metrics[2] = mn;
    metrics[3] = mx;
    metrics[4] = static_cast<double>(dark) / n;
    metrics[5] = static_cast<double>(bright) / n;
    return 0;
}

GEO_EXPORT int geo_gamma(const uint8_t* src, int h, int w, int channels, double gamma, uint8_t* dst) {
    if (!valid_shape(h, w, channels) || !src || !dst) return -1;
    uint8_t lut[256];
    for (int v = 0; v < 256; ++v) {
        lut[v] = clip_u8(std::pow(static_cast<double>(v) / 255.0, gamma) * 255.0);
    }
    const size_t n = static_cast<size_t>(h) * w * channels;
    for (size_t i = 0; i < n; ++i) dst[i] = lut[src[i]];
    return 0;
}

GEO_EXPORT int geo_equalize(const double* gray, int h, int w, uint8_t* dst, double* out_mean) {
    if (!valid_shape(h, w) || !gray || !dst || !out_mean) return -1;
    const size_t n = static_cast<size_t>(h) * w;
    int64_t hist[256] = {0};
    for (size_t i = 0; i < n; ++i) ++hist[std::max(0, std::min(255, static_cast<int>(std::floor(gray[i]))))];
    double cdf[256];
    double acc = 0.0;
    for (int t = 0; t < 256; ++t) {
        acc += static_cast<double>(hist[t]);
        cdf[t] = acc;
    }
    const double cmin = cdf[0], cmax = cdf[255];
    const double denom = std::max(cmax - cmin, 1e-6);
    for (int t = 0; t < 256; ++t) cdf[t] = (cdf[t] - cmin) / denom * 255.0;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = gray[i];
        double mapped;
        if (g <= 0.0) mapped = cdf[0];
        else if (g >= 255.0) mapped = cdf[255];
        else {
            const int lo = static_cast<int>(std::floor(g));
            mapped = cdf[lo] + (g - lo) * (cdf[lo + 1] - cdf[lo]);  // 与 np.interp 线性插值一致
        }
        dst[i] = clip_u8(mapped);
        sum += mapped;
    }
    *out_mean = sum / static_cast<double>(n);
    return 0;
}

GEO_EXPORT int geo_stretch(const uint8_t* src, int h, int w, int channels,
                           double low, double high, uint8_t* dst) {
    if (!valid_shape(h, w, channels) || !src || !dst || low >= high) return -1;
    const size_t plane = static_cast<size_t>(h) * w;
    std::vector<double> values(plane);
    for (int c = 0; c < channels; ++c) {
        for (size_t i = 0; i < plane; ++i) values[i] = src[i * channels + c];
        std::vector<double> sample = values;  // percentile 会原地重排，需保留原始像素
        const double lo = percentile(sample, low);
        const double hi = percentile(sample, high);
        const double denom = std::max(hi - lo, 1e-6);
        for (size_t i = 0; i < plane; ++i) {
            dst[i * channels + c] = clip_u8((values[i] - lo) / denom * 255.0);
        }
    }
    return 0;
}

GEO_EXPORT int geo_box_blur(const double* gray, int h, int w, int kernel,
                            uint8_t* dst, double* out_mean) {
    if (!valid_shape(h, w) || !gray || !dst) return -1;
    std::vector<double> out;
    box_blur_double(gray, h, w, kernel, out);
    const size_t n = static_cast<size_t>(h) * w;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dst[i] = clip_u8(out[i]);
        sum += out[i];
    }
    if (out_mean) *out_mean = sum / static_cast<double>(n);
    return 0;
}

GEO_EXPORT int geo_sharpen(const double* gray, int h, int w, double amount,
                           uint8_t* dst, double* out_std) {
    if (!valid_shape(h, w) || !gray || !dst) return -1;
    std::vector<double> blur;
    box_blur_double(gray, h, w, 3, blur);
    const size_t n = static_cast<size_t>(h) * w;
    std::vector<double> vals(n);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = gray[i];
        const double v = std::max(0.0, std::min(255.0, g + amount * (g - blur[i])));
        vals[i] = v;
        dst[i] = clip_u8(v);
        sum += v;
    }
    if (out_std) {
        const double mean = sum / static_cast<double>(n);
        double var = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double d = vals[i] - mean;
            var += d * d;
        }
        *out_std = std::sqrt(var / static_cast<double>(n));
    }
    return 0;
}

GEO_EXPORT int geo_sobel(const double* gray, int h, int w, double percentile_p,
                         uint8_t* dst, double* metrics) {
    if (!valid_shape(h, w) || !gray || !dst || !metrics) return -1;
    const size_t n = static_cast<size_t>(h) * w;
    std::vector<double> mag(n, 0.0);
    for (int y = 0; y < h; ++y) {
        const size_t row = static_cast<size_t>(y) * w;
        for (int x = 1; x < w - 1; ++x) {
            const double gx = -static_cast<double>(gray[row + x - 1]) + gray[row + x + 1];
            double gy = 0.0;
            if (y > 0 && y < h - 1) {
                gy = -static_cast<double>(gray[row - w + x]) + gray[row + w + x];
            }
            mag[row + x] = std::sqrt(gx * gx + gy * gy);
        }
        // x == 0 与 x == w-1 时 gx 为 0，但 gy 仍存在（与 numpy gx[:,1:-1] 一致）
        if (w > 1 && y > 0 && y < h - 1) {
            const double gy0 = -static_cast<double>(gray[row - w]) + gray[row + w];
            mag[row] = std::abs(gy0);
            const double gy1 = -static_cast<double>(gray[row - w + w - 1]) + gray[row + w + w - 1];
            mag[row + w - 1] = std::abs(gy1);
        }
    }
    std::vector<double> sample = mag;
    const double thr = std::max(35.0, percentile(sample, percentile_p));
    double sum = 0.0;
    size_t strong = 0;
    for (size_t i = 0; i < n; ++i) {
        dst[i] = clip_u8(mag[i]);
        sum += mag[i];
        if (mag[i] > thr) ++strong;
    }
    metrics[0] = sum / static_cast<double>(n);
    metrics[1] = static_cast<double>(strong) / n;
    metrics[2] = thr;
    return 0;
}

GEO_EXPORT int geo_otsu(const double* gray, int h, int w, int invert,
                        uint8_t* dst, double* metrics) {
    if (!valid_shape(h, w) || !gray || !dst || !metrics) return -1;
    const size_t n = static_cast<size_t>(h) * w;
    int64_t hist[256] = {0};
    for (size_t i = 0; i < n; ++i) ++hist[std::max(0, std::min(255, static_cast<int>(std::floor(gray[i]))))];
    double sum_all = 0.0;
    for (int t = 0; t < 256; ++t) sum_all += static_cast<double>(t) * hist[t];
    double sum_b = 0.0, w_b = 0.0, best_var = -1.0;
    double best_t = 128.0;
    for (int t = 0; t < 256; ++t) {
        w_b += hist[t];
        if (w_b == 0) continue;
        const double w_f = static_cast<double>(n) - w_b;
        if (w_f == 0) break;
        sum_b += static_cast<double>(t) * hist[t];
        const double m_b = sum_b / w_b;
        const double m_f = (sum_all - sum_b) / w_f;
        const double var = w_b * w_f * (m_b - m_f) * (m_b - m_f);
        if (var > best_var) { best_var = var; best_t = t; }
    }
    size_t fg = 0;
    for (size_t i = 0; i < n; ++i) {
        const bool mask = invert ? (static_cast<double>(gray[i]) < best_t)
                                 : (static_cast<double>(gray[i]) >= best_t);
        dst[i] = mask ? 255 : 0;
        if (mask) ++fg;
    }
    metrics[0] = best_t;
    metrics[1] = static_cast<double>(fg) / n;
    return 0;
}

GEO_EXPORT int geo_morph(const double* gray, int h, int w, int op, int kernel,
                         uint8_t* dst, double* out_ratio) {
    if (!valid_shape(h, w) || !gray || !dst) return -1;
    const size_t n = static_cast<size_t>(h) * w;
    std::vector<uint8_t> bin(n);
    for (size_t i = 0; i < n; ++i) bin[i] = gray[i] > 127 ? 1 : 0;
    morph_binary(bin.data(), h, w, op, kernel, dst);
    if (out_ratio) {
        size_t fg = 0;
        for (size_t i = 0; i < n; ++i) {
            dst[i] = dst[i] ? 255 : 0;
            if (dst[i]) ++fg;
        }
        *out_ratio = static_cast<double>(fg) / n;
    } else {
        for (size_t i = 0; i < n; ++i) dst[i] = dst[i] ? 255 : 0;
    }
    return 0;
}

GEO_EXPORT int geo_cc(const uint8_t* mask, int h, int w, int min_area, int limit,
                      double* objs, int* out_count) {
    if (!valid_shape(h, w) || !mask || !objs || !out_count) return -1;
    const size_t n = static_cast<size_t>(h) * w;
    std::vector<uint8_t> seen(n, 0);
    std::vector<int32_t> q(n);
    std::vector<Blob> found;
    const double min_a = static_cast<double>(min_area);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t start = static_cast<size_t>(y) * w + x;
            if (!mask[start] || seen[start]) continue;
            size_t head = 0, tail = 0;
            q[tail++] = static_cast<int32_t>(start);
            seen[start] = 1;
            int64_t count = 0, sy = 0, sx = 0;
            int x0 = x, x1 = x, y0 = y, y1 = y;
            while (head < tail) {
                const int32_t idx = q[head++];
                const int cy = idx / w;
                const int cx = idx - cy * w;
                ++count; sy += cy; sx += cx;
                x0 = std::min(x0, cx); x1 = std::max(x1, cx);
                y0 = std::min(y0, cy); y1 = std::max(y1, cy);
                const int neighbors[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
                for (int d = 0; d < 4; ++d) {
                    const int ny = cy + neighbors[d][0], nx = cx + neighbors[d][1];
                    if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
                    const size_t ni = static_cast<size_t>(ny) * w + nx;
                    if (mask[ni] && !seen[ni]) {
                        seen[ni] = 1;
                        q[tail++] = static_cast<int32_t>(ni);
                    }
                }
            }
            if (static_cast<double>(count) < min_a) continue;
            found.push_back({static_cast<double>(count),
                             static_cast<double>(x0), static_cast<double>(y0),
                             static_cast<double>(x1), static_cast<double>(y1),
                             static_cast<double>(sx) / count, static_cast<double>(sy) / count});
        }
    }
    std::sort(found.begin(), found.end(), [](const Blob& a, const Blob& b) { return a.area > b.area; });
    const int cnt = std::min(limit, static_cast<int>(found.size()));
    for (int i = 0; i < cnt; ++i) {
        const Blob& b = found[i];
        objs[i * 7 + 0] = b.area;
        objs[i * 7 + 1] = b.x0;
        objs[i * 7 + 2] = b.y0;
        objs[i * 7 + 3] = b.x1;
        objs[i * 7 + 4] = b.y1;
        objs[i * 7 + 5] = b.cx;
        objs[i * 7 + 6] = b.cy;
    }
    *out_count = cnt;
    return 0;
}

GEO_EXPORT int geo_ndvi(const double* nir, const double* red, int h, int w,
                        uint8_t* dst, double* metrics) {
    if (!valid_shape(h, w) || !nir || !red || !dst || !metrics) return -1;
    const size_t n = static_cast<size_t>(h) * w;
    double sum = 0.0;
    size_t valid_cnt = 0, water = 0, bare = 0, urban = 0, veg = 0;
    for (size_t i = 0; i < n; ++i) {
        const double a = nir[i], b = red[i];
        const double denom = a + b;
        if (std::fabs(denom) <= 1e-6) { dst[i] = 0; continue; }
        const double idx = (a - b) / denom;
        ++valid_cnt;
        sum += idx;
        if (idx < 0) ++water;
        else if (idx < 0.2) ++bare;
        else if (idx < 0.5) ++urban;
        else ++veg;
        dst[i] = clip_u8((idx + 1.0) / 2.0 * 255.0);
    }
    const double d = static_cast<double>(valid_cnt ? valid_cnt : 1);
    metrics[0] = valid_cnt ? sum / d : 0.0;
    metrics[1] = static_cast<double>(valid_cnt) / n;
    metrics[2] = static_cast<double>(water) / d;
    metrics[3] = static_cast<double>(bare) / d;
    metrics[4] = static_cast<double>(urban) / d;
    metrics[5] = static_cast<double>(veg) / d;
    return 0;
}

GEO_EXPORT int geo_ndwi(const double* green, const double* nir, int h, int w,
                        uint8_t* dst, double* metrics) {
    if (!valid_shape(h, w) || !green || !nir || !dst || !metrics) return -1;
    const size_t n = static_cast<size_t>(h) * w;
    double sum = 0.0;
    size_t valid_cnt = 0, water = 0;
    for (size_t i = 0; i < n; ++i) {
        const double g = green[i], a = nir[i];
        const double denom = g + a;
        if (std::fabs(denom) <= 1e-6) { dst[i] = 0; continue; }
        const double idx = (g - a) / denom;
        ++valid_cnt;
        sum += idx;
        if (idx > 0) ++water;
        dst[i] = clip_u8((idx + 1.0) / 2.0 * 255.0);
    }
    const double d = static_cast<double>(valid_cnt ? valid_cnt : 1);
    metrics[0] = valid_cnt ? sum / d : 0.0;
    metrics[1] = static_cast<double>(water) / d;
    return 0;
}

GEO_EXPORT int geo_change(const double* a, const double* b, int h, int w,
                          double percentile_p, uint8_t* dst, double* metrics) {
    if (!valid_shape(h, w) || !a || !b || !dst || !metrics) return -1;
    const size_t n = static_cast<size_t>(h) * w;
    std::vector<double> diff(n);
    double sum = 0.0, mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
        diff[i] = d;
        sum += d;
        mx = std::max(mx, d);
    }
    std::vector<double> sample = diff;
    const double thr = std::max(25.0, percentile(sample, percentile_p));
    const double scale = std::max(1.0, mx);
    size_t changed = 0;
    for (size_t i = 0; i < n; ++i) {
        dst[i] = clip_u8(diff[i] / scale * 255.0);
        if (diff[i] >= thr) ++changed;
    }
    metrics[0] = sum / static_cast<double>(n);
    metrics[1] = static_cast<double>(changed) / n;
    metrics[2] = thr;
    return 0;
}

// 假彩色合成：mode=0 时输出 NIR-R-G（rgb 为 RGB，nir 为单波段）；
// mode=1 时输出 RGB 通道重排近似假彩色 [G, R, B]。
GEO_EXPORT int geo_false_color(const uint8_t* rgb, const uint8_t* nir, int h, int w,
                               int channels, int mode, uint8_t* dst) {
    if (!valid_shape(h, w) || !rgb || !dst) return -1;
    const size_t n = static_cast<size_t>(h) * w;
    if (mode == 0) {
        if (!nir || channels < 3) return -1;
        for (size_t i = 0; i < n; ++i) {
            dst[3 * i] = nir[i];
            dst[3 * i + 1] = rgb[3 * i];
            dst[3 * i + 2] = rgb[3 * i + 1];
        }
    } else if (mode == 1) {
        if (channels < 3) return -1;
        for (size_t i = 0; i < n; ++i) {
            dst[3 * i] = rgb[3 * i + 1];
            dst[3 * i + 1] = rgb[3 * i];
            dst[3 * i + 2] = rgb[3 * i + 2];
        }
    } else {
        return -1;
    }
    return 0;
}
