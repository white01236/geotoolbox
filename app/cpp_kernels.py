"""C++ 内核的 ctypes 封装：输入输出与 app/tools.py 的 numpy 实现保持语义一致。"""

import ctypes

import numpy as np

from . import native
from .imageio import ImageData

P_U8 = ctypes.POINTER(ctypes.c_uint8)
P_D = ctypes.POINTER(ctypes.c_double)
P_I = ctypes.POINTER(ctypes.c_int)

NATIVE_TOOLS = {
    "image.stats", "image.stretch_contrast", "image.gamma", "image.equalize",
    "image.smooth", "image.sharpen", "image.sobel", "image.otsu",
    "image.morphology", "image.blobs", "rs.ndvi", "rs.ndwi", "rs.change_detect",
    "rs.false_color",
}

_MORPH_OPS = {"dilate": 0, "erode": 1, "open": 2, "close": 3}
_SIGNATURES = {}


class NativeUnavailable(RuntimeError):
    pass


def _lib():
    lib = native.lib()
    if lib is None:
        raise NativeUnavailable(native.status().get("error") or "C++ 内核不可用")
    if not _SIGNATURES:
        _bind(lib)
    return lib


def _bind(lib):
    sigs = {
        "geo_version": ([ctypes.c_char_p, ctypes.c_int], ctypes.c_int),
        "geo_stats": ([P_D, ctypes.c_int, ctypes.c_int, P_D, P_I], ctypes.c_int),
        "geo_gamma": ([P_U8, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, P_U8], ctypes.c_int),
        "geo_equalize": ([P_D, ctypes.c_int, ctypes.c_int, P_U8, P_D], ctypes.c_int),
        "geo_stretch": ([P_U8, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, P_U8], ctypes.c_int),
        "geo_box_blur": ([P_D, ctypes.c_int, ctypes.c_int, ctypes.c_int, P_U8, P_D], ctypes.c_int),
        "geo_sharpen": ([P_D, ctypes.c_int, ctypes.c_int, ctypes.c_double, P_U8, P_D], ctypes.c_int),
        "geo_sobel": ([P_D, ctypes.c_int, ctypes.c_int, ctypes.c_double, P_U8, P_D], ctypes.c_int),
        "geo_otsu": ([P_D, ctypes.c_int, ctypes.c_int, ctypes.c_int, P_U8, P_D], ctypes.c_int),
        "geo_morph": ([P_D, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, P_U8, P_D], ctypes.c_int),
        "geo_cc": ([P_U8, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, P_D, P_I], ctypes.c_int),
        "geo_ndvi": ([P_D, P_D, ctypes.c_int, ctypes.c_int, P_U8, P_D], ctypes.c_int),
        "geo_ndwi": ([P_D, P_D, ctypes.c_int, ctypes.c_int, P_U8, P_D], ctypes.c_int),
        "geo_change": ([P_D, P_D, ctypes.c_int, ctypes.c_int, ctypes.c_double, P_U8, P_D], ctypes.c_int),
        "geo_false_color": ([P_U8, P_U8, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, P_U8], ctypes.c_int),
    }
    for name, (args, ret) in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = ret
        _SIGNATURES[name] = fn


def _u8(arr):
    a = np.ascontiguousarray(arr, dtype=np.uint8)
    return a, a.ctypes.data_as(P_U8)


def _d(arr):
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return a, a.ctypes.data_as(P_D)


def _call(name, *args):
    _lib()
    fn = _SIGNATURES[name]
    rc = fn(*args)
    if rc != 0:
        raise NativeUnavailable(f"C++ 内核 {name} 返回错误码 {rc}")


def _gray_out(arr, src, suffix) -> ImageData:
    return ImageData(arr, src.name + "·" + suffix, 1)


def _rgb_out(arr, src, suffix) -> ImageData:
    return ImageData(arr, src.name + "·" + suffix, 3)


def _require_secondary(ctx: dict) -> np.ndarray:
    sec = ctx.get("secondary")
    if sec is None:
        raise ValueError("该工具需要第二张影像（上传时作为「影像 2」，或选择示例中的配对波段）")
    if (sec.height, sec.width) != (ctx["image"].height, ctx["image"].width):
        raise ValueError("两张影像尺寸不一致，请先配准或裁剪到相同大小")
    return sec.gray


def connected_components(mask: np.ndarray, min_area: float = 12, limit: int = 10) -> list[dict]:
    """C++ 4 邻域连通域标记；先缩放到 320 边以内，与 numpy 版策略相同。"""
    h, w = mask.shape
    scale = min(1.0, 320 / max(h, w))
    if scale < 1.0:
        ys = np.linspace(0, h - 1, max(1, int(h * scale))).astype(int)
        xs = np.linspace(0, w - 1, max(1, int(w * scale))).astype(int)
        m = mask[np.ix_(ys, xs)]
        factor = (h / max(1, m.shape[0])) * (w / max(1, m.shape[1]))
    else:
        m, factor = mask, 1.0
    mm, pm = _u8(m.astype(np.uint8))
    limit = max(1, int(limit))
    out = np.zeros(limit * 7, dtype=np.float64)
    count = ctypes.c_int(0)
    _call("geo_cc", pm, mm.shape[0], mm.shape[1], int(min_area), limit,
          out.ctypes.data_as(P_D), ctypes.byref(count))
    result = []
    for i in range(count.value):
        area, x0, y0, x1, y1, cx, cy = out[i * 7:(i + 1) * 7]
        result.append({
            "area": round(area * factor, 1),
            "bbox": [int(x0), int(y0), int(x1), int(y1)],
            "centroid": [round(cx, 1), round(cy, 1)],
        })
    return result


def _stats(ctx, params):
    img = ctx["image"]
    g, pg = _d(img.gray)
    metrics = np.zeros(6, dtype=np.float64)
    hist = np.zeros(16, dtype=np.int32)
    _call("geo_stats", pg, img.height, img.width, metrics.ctypes.data_as(P_D), hist.ctypes.data_as(P_I))
    mean, std, mn, mx, dark, bright = metrics
    return {
        "image": None,
        "message": f"尺寸 {img.width}×{img.height}，灰度均值 {mean:.1f}，标准差 {std:.1f}",
        "metrics": {
            "mean": round(float(mean), 2), "std": round(float(std), 2),
            "min": int(mn), "max": int(mx),
            "dark_ratio": round(float(dark), 4), "bright_ratio": round(float(bright), 4),
            "histogram_16": [int(v) for v in hist] if params.get("detail", True) else [],
        },
        "backend": "cpp",
    }


def _gamma(ctx, params):
    img = ctx["image"]
    arr = img.array
    channels = 1 if arr.ndim == 2 else arr.shape[2]
    src, psrc = _u8(arr)
    dst = np.empty_like(src)
    pdst = dst.ctypes.data_as(P_U8)
    _call("geo_gamma", psrc, img.height, img.width, channels, float(params.get("gamma", 0.8)), pdst)
    out = dst.reshape(arr.shape)
    return {
        "image": _gray_out(out, img, "伽马校正") if channels == 1 else _rgb_out(out, img, "伽马校正"),
        "message": f"完成 gamma={float(params.get('gamma', 0.8))} 校正",
        "metrics": {"gamma": float(params.get("gamma", 0.8))},
        "backend": "cpp",
    }


def _equalize(ctx, params):
    img = ctx["image"]
    g, pg = _d(img.gray)
    dst = np.empty(img.height * img.width, dtype=np.uint8)
    out_mean = ctypes.c_double(0.0)
    _call("geo_equalize", pg, img.height, img.width, dst.ctypes.data_as(P_U8),
          ctypes.byref(out_mean))
    out = dst.reshape((img.height, img.width))
    return {
        "image": _gray_out(out, img, "均衡化"),
        "message": "完成直方图均衡化",
        "metrics": {"mean_after": round(out_mean.value, 2)},
        "backend": "cpp",
    }


def _stretch(ctx, params):
    img = ctx["image"]
    arr = img.array
    channels = 1 if arr.ndim == 2 else arr.shape[2]
    low, high = float(params.get("low", 2)), float(params.get("high", 98))
    if low >= high:
        raise ValueError("low 必须小于 high")
    src, psrc = _u8(arr)
    dst = np.empty_like(src)
    _call("geo_stretch", psrc, img.height, img.width, channels, low, high, dst.ctypes.data_as(P_U8))
    out = dst.reshape(arr.shape)
    return {
        "image": _gray_out(out, img, "对比度拉伸") if channels == 1 else _rgb_out(out, img, "对比度拉伸"),
        "message": f"按 {low}%–{high}% 分位完成线性拉伸",
        "metrics": {"low_percentile": low, "high_percentile": high},
        "backend": "cpp",
    }


def _smooth(ctx, params):
    img = ctx["image"]
    g, pg = _d(img.gray)
    kernel = int(params.get("kernel", 3))
    dst = np.empty(img.height * img.width, dtype=np.uint8)
    out_mean = ctypes.c_double(0.0)
    _call("geo_box_blur", pg, img.height, img.width, kernel, dst.ctypes.data_as(P_U8),
          ctypes.byref(out_mean))
    out = dst.reshape((img.height, img.width))
    return {
        "image": _gray_out(out, img, "平滑"),
        "message": f"完成 {kernel}×{kernel} 均值平滑",
        "metrics": {"kernel": kernel, "mean_after": round(out_mean.value, 2)},
        "backend": "cpp",
    }


def _sharpen(ctx, params):
    img = ctx["image"]
    g, pg = _d(img.gray)
    amount = float(params.get("amount", 1.2))
    dst = np.empty(img.height * img.width, dtype=np.uint8)
    out_std = ctypes.c_double(0.0)
    _call("geo_sharpen", pg, img.height, img.width, amount, dst.ctypes.data_as(P_U8),
          ctypes.byref(out_std))
    out = dst.reshape((img.height, img.width))
    return {
        "image": _gray_out(out, img, "锐化"),
        "message": f"完成强度 {amount} 的锐化",
        "metrics": {"amount": amount, "std_after": round(out_std.value, 2)},
        "backend": "cpp",
    }


def _sobel(ctx, params):
    img = ctx["image"]
    g, pg = _d(img.gray)
    p = float(params.get("percentile", 88))
    dst = np.empty(img.height * img.width, dtype=np.uint8)
    metrics = np.zeros(3, dtype=np.float64)
    _call("geo_sobel", pg, img.height, img.width, p, dst.ctypes.data_as(P_U8),
          metrics.ctypes.data_as(P_D))
    grad_mean, edge_ratio, thr = metrics
    return {
        "image": _gray_out(dst.reshape((img.height, img.width)), img, "Sobel边缘"),
        "message": f"梯度均值 {grad_mean:.1f}，强边缘占比 {edge_ratio * 100:.1f}%",
        "metrics": {"gradient_mean": round(float(grad_mean), 2),
                    "edge_ratio": round(float(edge_ratio), 4), "threshold": round(float(thr), 1)},
        "backend": "cpp",
    }


def _otsu(ctx, params):
    img = ctx["image"]
    g, pg = _d(img.gray)
    invert = 1 if params.get("invert", False) else 0
    dst = np.empty(img.height * img.width, dtype=np.uint8)
    metrics = np.zeros(2, dtype=np.float64)
    _call("geo_otsu", pg, img.height, img.width, invert, dst.ctypes.data_as(P_U8),
          metrics.ctypes.data_as(P_D))
    thr, fg_ratio = metrics
    return {
        "image": ImageData(dst.reshape((img.height, img.width)), img.name + "·Otsu", 1),
        "message": f"Otsu 阈值 {thr:.0f}，前景占比 {fg_ratio * 100:.1f}%",
        "metrics": {"threshold": round(float(thr), 1), "foreground_ratio": round(float(fg_ratio), 4)},
        "backend": "cpp",
    }


def _morphology(ctx, params):
    img = ctx["image"]
    g, pg = _d(img.gray)
    binary = g > 127
    op = params.get("op", "open")
    if op not in _MORPH_OPS:
        raise ValueError(f"不支持的形态学操作：{op}")
    kernel = int(params.get("kernel", 3))
    dst = np.empty(img.height * img.width, dtype=np.uint8)
    ratio = ctypes.c_double(0.0)
    _call("geo_morph", pg, img.height, img.width, _MORPH_OPS[op], kernel,
          dst.ctypes.data_as(P_U8), ctypes.byref(ratio))
    return {
        "image": ImageData(dst.reshape((img.height, img.width)), img.name + "·形态学" + op, 1),
        "message": f"完成 {op} 运算（{kernel}×{kernel}），前景占比 {ratio.value * 100:.1f}%",
        "metrics": {"op": op, "kernel": kernel, "foreground_ratio": round(ratio.value, 4)},
        "backend": "cpp",
    }


def _blobs(ctx, params):
    img = ctx["image"]
    g = img.gray
    mask = g > (127 if g.max() <= 255 and np.unique(g).size <= 2 else float(np.percentile(g, 90)))
    objs = connected_components(mask, float(params.get("min_area", 20)), int(params.get("top", 8)))
    base = np.repeat(np.clip(g / max(1, g.max()) * 200, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
    sy, sx = base.shape[0] / max(1, g.shape[0]), base.shape[1] / max(1, g.shape[1])
    for o in objs:
        x0, y0, x1, y1 = o["bbox"]
        y0, y1 = int(y0 * sy), min(base.shape[0], max(int(y1 * sy) + 1, int(y0 * sy) + 1))
        x0, x1 = int(x0 * sx), min(base.shape[1], max(int(x1 * sx) + 1, int(x0 * sx) + 1))
        base[y0:y1, x0:x1, 0] = 255
        base[y0:y1, x0:x1, 1] = 70
        base[y0:y1, x0:x1, 2] = 70
    return {
        "image": ImageData(base, img.name + "·目标框选", 3),
        "message": f"检出 {len(objs)} 个目标，最大面积 {objs[0]['area'] if objs else 0} 像元",
        "metrics": {"count": len(objs), "max_area": objs[0]["area"] if objs else 0, "objects": objs},
        "backend": "cpp",
    }


def _ndvi(ctx, params):
    nir_img = ctx["image"]
    sec = ctx.get("secondary")
    approximate = False
    if sec is not None:
        nir, red, note = nir_img.gray, sec.gray, "NIR / Red 双波段"
    elif nir_img.bands >= 3:
        nir, red, note = nir_img.channel(1), nir_img.channel(0), "RGB 近似（G≈NIR, R≈Red）"
        approximate = True
    else:
        raise ValueError("NDVI 需要 NIR 与 Red 两个波段：请提供第二张影像（Red 波段）")
    if nir.shape != red.shape:
        raise ValueError("NIR 与 Red 影像尺寸不一致")
    pn, A = _d(nir)
    pr, B = _d(red)
    dst = np.empty(nir_img.height * nir_img.width, dtype=np.uint8)
    metrics = np.zeros(6, dtype=np.float64)
    _call("geo_ndvi", A, B, nir_img.height, nir_img.width, dst.ctypes.data_as(P_U8),
          metrics.ctypes.data_as(P_D))
    mean, valid_ratio, water, bare, urban, veg = metrics
    ratios = {"water": water, "bare": bare, "urban": urban, "vegetation": veg}
    return {
        "image": ImageData(dst.reshape((nir_img.height, nir_img.width)), nir_img.name + "·NDVI", 1, note=note),
        "message": f"NDVI 均值 {mean:.3f}（{note}），植被占比 {ratios['vegetation'] * 100:.1f}%",
        "metrics": {"mean": round(float(mean), 4), "valid_ratio": round(float(valid_ratio), 4),
                    "class_ratio": {k: round(float(x), 4) for k, x in ratios.items()},
                    "approximate": approximate},
        "backend": "cpp",
    }


def _ndwi(ctx, params):
    green_img = ctx["image"]
    sec = ctx.get("secondary")
    approximate = False
    if sec is not None:
        green, nir, note = green_img.gray, sec.gray, "Green / NIR 双波段"
    elif green_img.bands >= 3:
        green, nir, note = green_img.channel(1), green_img.channel(2), "RGB 近似（G / B≈NIR）"
        approximate = True
    else:
        raise ValueError("NDWI 需要 Green 与 NIR 两个波段")
    if green.shape != nir.shape:
        raise ValueError("Green 与 NIR 影像尺寸不一致")
    pg, A = _d(green)
    pn, B = _d(nir)
    dst = np.empty(green_img.height * green_img.width, dtype=np.uint8)
    metrics = np.zeros(2, dtype=np.float64)
    _call("geo_ndwi", A, B, green_img.height, green_img.width, dst.ctypes.data_as(P_U8),
          metrics.ctypes.data_as(P_D))
    mean, water = metrics
    return {
        "image": ImageData(dst.reshape((green_img.height, green_img.width)), green_img.name + "·NDWI", 1, note=note),
        "message": f"NDWI 均值 {mean:.3f}（{note}），水体候选占比 {water * 100:.1f}%",
        "metrics": {"mean": round(float(mean), 4), "water_ratio": round(float(water), 4),
                    "approximate": approximate},
        "backend": "cpp",
    }


def _change_detect(ctx, params):
    before = ctx["image"]
    after = ctx.get("secondary")
    if after is None:
        raise ValueError("变化检测需要第二张影像（上传时作为「影像 2」，或选择示例中的配对波段）")
    if (after.height, after.width) != (before.height, before.width):
        raise ValueError("两张影像尺寸不一致，请先配准或裁剪到相同大小")
    pa, A = _d(before.gray)
    pb, B = _d(after.gray)
    p = float(params.get("percentile", 92))
    dst = np.empty(before.height * before.width, dtype=np.uint8)
    metrics = np.zeros(3, dtype=np.float64)
    _call("geo_change", A, B, before.height, before.width, p, dst.ctypes.data_as(P_U8),
          metrics.ctypes.data_as(P_D))
    mean_diff, changed_ratio, thr = metrics
    vis = dst.reshape((before.height, before.width))
    diff = np.abs(pa - pb)
    regions = connected_components(diff >= thr, min_area=20)
    return {
        "image": ImageData(vis, before.name + "·变化差分", 1),
        "message": f"平均绝对差 {mean_diff:.1f}，显著变化像元 {changed_ratio * 100:.1f}%，检出 {len(regions)} 个区域",
        "metrics": {"mean_abs_diff": round(float(mean_diff), 2),
                    "changed_ratio": round(float(changed_ratio), 4),
                    "threshold": round(float(thr), 1), "regions": regions},
        "backend": "cpp",
    }


def _false_color(ctx, params):
    img = ctx["image"]
    sec = ctx.get("secondary")
    h, w = img.height, img.width
    dst = np.empty((h, w, 3), dtype=np.uint8)
    src_arr, src_ptr = _u8(img.array)
    if sec is not None and img.bands >= 3:
        nir_arr, nir_ptr = _u8(sec.gray)
        _call("geo_false_color", src_ptr, nir_ptr, h, w, img.bands, 0, dst.ctypes.data_as(P_U8))
        note = "NIR-R-G 标准假彩色"
    elif img.bands >= 3:
        _call("geo_false_color", src_ptr, None, h, w, img.bands, 1, dst.ctypes.data_as(P_U8))
        note = "RGB 通道重排近似假彩色"
    else:
        raise ValueError("假彩色合成需要 RGB 影像（可选配第二张 NIR 波段）")
    return {
        "image": ImageData(dst, img.name + "·假彩色", 3, note=note),
        "message": f"完成 {note}",
        "metrics": {"mode": note},
        "backend": "cpp",
    }


_DISPATCH = {
    "image.stats": _stats, "image.stretch_contrast": _stretch, "image.gamma": _gamma,
    "image.equalize": _equalize, "image.smooth": _smooth, "image.sharpen": _sharpen,
    "image.sobel": _sobel, "image.otsu": _otsu, "image.morphology": _morphology,
    "image.blobs": _blobs, "rs.ndvi": _ndvi, "rs.ndwi": _ndwi,
    "rs.change_detect": _change_detect, "rs.false_color": _false_color,
}


def run(name: str, ctx: dict, params: dict | None = None) -> dict:
    if name not in NATIVE_TOOLS:
        raise NativeUnavailable(f"工具 {name} 无 C++ 实现")
    return _DISPATCH[name](ctx, params or {})
