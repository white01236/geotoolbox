"""工具注册表与遥感 / CV 算子库。

每个工具声明参数 schema，供规则规划器与可选 LLM 规划器做参数校验；
run(ctx, params) 中 ctx = {"image": ImageData, "secondary": ImageData|None}。
"""

import contextvars
from collections import deque

import numpy as np

from . import cpp_kernels, native
from .imageio import ImageData, preview

TOOLS: dict[str, dict] = {}
BACKEND = contextvars.ContextVar("geopipe_backend", default="auto")

def _native(name: str, ctx: dict, params: dict):
    """优先调用 C++ 内核；不可用时返回 None 让 numpy 实现接管。"""
    if BACKEND.get() != "numpy" and name in cpp_kernels.NATIVE_TOOLS and native.available():
        try:
            return cpp_kernels.run(name, ctx, params)
        except (cpp_kernels.NativeUnavailable, ValueError):
            pass
    return None



def tool(name: str, label: str, category: str, description: str, params: list[dict] | None = None):
    def decorator(fn):
        TOOLS[name] = {
            "name": name, "label": label, "category": category,
            "description": description, "params": params or [], "run": fn,
        }
        return fn
    return decorator


def _require_secondary(ctx: dict, hint: str) -> ImageData:
    sec = ctx.get("secondary")
    if sec is None:
        raise ValueError(f"{hint} 需要第二张影像（上传时作为「影像 2」，或选择示例中的配对波段）")
    if (sec.height, sec.width) != (ctx["image"].height, ctx["image"].width):
        raise ValueError("两张影像尺寸不一致，请先配准或裁剪到相同大小")
    return sec


def _gray_out(arr: np.ndarray, src: ImageData, suffix: str) -> ImageData:
    return ImageData(np.clip(arr, 0, 255).astype(np.uint8), src.name + "·" + suffix, 1)


def _rgb_out(arr: np.ndarray, src: ImageData, suffix: str) -> ImageData:
    return ImageData(np.clip(arr, 0, 255).astype(np.uint8), src.name + "·" + suffix, 3)


@tool("image.stats", "影像统计", "分析", "输出尺寸、波段、均值、标准差、极值与 16 段亮度直方图", [
    {"name": "detail", "type": "boolean", "default": True, "desc": "是否输出直方图"},
])
def image_stats(ctx, params):
    if out := _native("image.stats", ctx, params):
        return out
    g = ctx["image"].gray
    hist, _ = np.histogram(g, bins=16, range=(0, 256))
    return {
        "image": None,
        "message": f"尺寸 {ctx['image'].width}×{ctx['image'].height}，灰度均值 {g.mean():.1f}，标准差 {g.std():.1f}",
        "metrics": {
            "mean": round(float(g.mean()), 2), "std": round(float(g.std()), 2),
            "min": int(g.min()), "max": int(g.max()),
            "dark_ratio": round(float((g < 32).mean()), 4),
            "bright_ratio": round(float((g > 224).mean()), 4),
            "histogram_16": [int(v) for v in hist] if params.get("detail", True) else [],
        },
    }


@tool("image.stretch_contrast", "百分比对比度拉伸", "增强", "按百分位截断后线性拉伸到 0–255，增强遥感影像对比度", [
    {"name": "low", "type": "number", "default": 2, "min": 0, "max": 45, "desc": "低分位百分比"},
    {"name": "high", "type": "number", "default": 98, "min": 55, "max": 100, "desc": "高分位百分比"},
])
def stretch_contrast(ctx, params):
    if out := _native("image.stretch_contrast", ctx, params):
        return out
    arr = ctx["image"].array.astype(np.float64)
    low, high = float(params.get("low", 2)), float(params.get("high", 98))
    if low >= high:
        raise ValueError("low 必须小于 high")
    if arr.ndim == 2:
        lo, hi = np.percentile(arr, [low, high])
        out = np.clip((arr - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
    else:
        out = np.zeros_like(arr)
        for c in range(arr.shape[2]):
            lo, hi = np.percentile(arr[:, :, c], [low, high])
            out[:, :, c] = np.clip((arr[:, :, c] - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
    return {
        "image": _gray_out(out, ctx["image"], "对比度拉伸") if out.ndim == 2 else _rgb_out(out, ctx["image"], "对比度拉伸"),
        "message": f"按 {low}%–{high}% 分位完成线性拉伸",
        "metrics": {"low_percentile": low, "high_percentile": high},
    }


@tool("image.gamma", "伽马校正", "增强", "通过幂律变换调整明暗，gamma<1 提亮暗部，gamma>1 压暗", [
    {"name": "gamma", "type": "number", "default": 0.8, "min": 0.2, "max": 3.0, "desc": "伽马系数"},
])
def gamma_correction(ctx, params):
    if out := _native("image.gamma", ctx, params):
        return out
    gamma = float(params.get("gamma", 0.8))
    arr = ctx["image"].array.astype(np.float64) / 255.0
    out = np.clip(np.power(arr, gamma) * 255, 0, 255)
    return {
        "image": _gray_out(out, ctx["image"], "伽马校正") if out.ndim == 2 else _rgb_out(out, ctx["image"], "伽马校正"),
        "message": f"完成 gamma={gamma} 校正",
        "metrics": {"gamma": gamma},
    }


@tool("image.equalize", "直方图均衡化", "增强", "按灰度 CDF 重映射，使亮度分布更均匀", [])
def equalize(ctx, params):
    if out := _native("image.equalize", ctx, params):
        return out
    g = ctx["image"].gray
    hist, _ = np.histogram(g, bins=256, range=(0, 256))
    cdf = hist.cumsum().astype(np.float64)
    cdf = (cdf - cdf.min()) / max(cdf.max() - cdf.min(), 1e-6) * 255
    out = np.interp(g, np.arange(256), cdf)
    return {
        "image": _gray_out(out, ctx["image"], "均衡化"),
        "message": "完成直方图均衡化",
        "metrics": {"mean_after": round(float(out.mean()), 2)},
    }


def _box_blur(arr: np.ndarray, kernel: int) -> np.ndarray:
    k = max(3, min(9, int(kernel) | 1))
    pad = k // 2
    padded = np.pad(arr, pad, mode="edge")
    acc = np.zeros_like(arr, dtype=np.float64)
    for dy in range(k):
        for dx in range(k):
            acc += padded[dy:dy + arr.shape[0], dx:dx + arr.shape[1]]
    return acc / (k * k)


@tool("image.smooth", "均值平滑滤波", "滤波", "方形窗口均值滤波，抑制椒盐与高频噪声", [
    {"name": "kernel", "type": "integer", "default": 3, "min": 3, "max": 9, "desc": "奇数核尺寸"},
])
def smooth(ctx, params):
    if out := _native("image.smooth", ctx, params):
        return out
    kernel = int(params.get("kernel", 3))
    g = ctx["image"].gray
    out = _box_blur(g, kernel)
    return {
        "image": _gray_out(out, ctx["image"], "平滑"),
        "message": f"完成 {kernel}×{kernel} 均值平滑",
        "metrics": {"kernel": kernel, "mean_after": round(float(out.mean()), 2)},
    }


@tool("image.sharpen", "Unsharp 锐化", "滤波", "原始影像减去平滑版本并叠加，突出地物边界", [
    {"name": "amount", "type": "number", "default": 1.2, "min": 0.2, "max": 3.0, "desc": "锐化强度"},
])
def sharpen(ctx, params):
    if out := _native("image.sharpen", ctx, params):
        return out
    amount = float(params.get("amount", 1.2))
    g = ctx["image"].gray
    out = np.clip(g + amount * (g - _box_blur(g, 3)), 0, 255)
    return {
        "image": _gray_out(out, ctx["image"], "锐化"),
        "message": f"完成强度 {amount} 的锐化",
        "metrics": {"amount": amount, "std_after": round(float(out.std()), 2)},
    }


@tool("image.sobel", "Sobel 边缘提取", "特征", "一阶梯度幅值提取边缘，输出边缘强度图", [
    {"name": "percentile", "type": "number", "default": 88, "min": 50, "max": 99, "desc": "强边缘分位阈值"},
])
def sobel(ctx, params):
    if out := _native("image.sobel", ctx, params):
        return out
    g = ctx["image"].gray
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = -g[:, :-2] + g[:, 2:]
    gy[1:-1, :] = -g[:-2, :] + g[2:, :]
    mag = np.sqrt(gx * gx + gy * gy)
    p = float(params.get("percentile", 88))
    thr = max(35.0, float(np.percentile(mag, p)))
    return {
        "image": _gray_out(mag, ctx["image"], "Sobel边缘"),
        "message": f"梯度均值 {mag.mean():.1f}，强边缘占比 {(mag > thr).mean() * 100:.1f}%",
        "metrics": {"gradient_mean": round(float(mag.mean()), 2),
                    "edge_ratio": round(float((mag > thr).mean()), 4), "threshold": round(thr, 1)},
    }


def otsu_threshold(g: np.ndarray) -> float:
    hist, _ = np.histogram(g.astype(np.uint8).ravel(), bins=256, range=(0, 256))
    total = g.size
    sum_all = np.dot(np.arange(256), hist)
    sum_b, w_b = 0.0, 0.0
    best_t, best_var = 128.0, -1.0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b, m_f = sum_b / w_b, (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_var:
            best_var, best_t = var, float(t)
    return best_t


@tool("image.otsu", "Otsu 自动阈值二值化", "分割", "最大化类间方差求全局阈值，输出 0/255 二值图", [
    {"name": "invert", "type": "boolean", "default": False, "desc": "是否反转前景/背景"},
])
def otsu(ctx, params):
    if out := _native("image.otsu", ctx, params):
        return out
    g = ctx["image"].gray
    thr = otsu_threshold(g)
    mask = g >= thr
    if params.get("invert", False):
        mask = ~mask
    out = np.where(mask, 255, 0).astype(np.uint8)
    return {
        "image": ImageData(out, ctx["image"].name + "·Otsu", 1),
        "message": f"Otsu 阈值 {thr:.0f}，前景占比 {mask.mean() * 100:.1f}%",
        "metrics": {"threshold": round(thr, 1), "foreground_ratio": round(float(mask.mean()), 4)},
    }


def _morph_binary(mask: np.ndarray, op: str, kernel: int) -> np.ndarray:
    k = max(3, min(9, int(kernel) | 1))
    pad = k // 2
    p = np.pad(mask, pad, mode="constant", constant_values=False)
    dil = np.zeros_like(mask, dtype=bool)
    ero = np.ones_like(mask, dtype=bool)
    for dy in range(k):
        for dx in range(k):
            win = p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
            dil |= win
            ero &= win
    if op == "dilate":
        return dil
    if op == "erode":
        return ero
    if op == "open":
        return _morph_binary(dil, "erode", k)
    if op == "close":
        return _morph_binary(ero, "dilate", k)
    raise ValueError(f"不支持的形态学操作：{op}")


@tool("image.morphology", "形态学运算", "分割", "对二值图执行开/闭/膨胀/腐蚀，去除小噪点或填补空洞", [
    {"name": "op", "type": "string", "default": "open", "enum": ["open", "close", "dilate", "erode"], "desc": "操作类型"},
    {"name": "kernel", "type": "integer", "default": 3, "min": 3, "max": 9, "desc": "奇数核尺寸"},
])
def morphology(ctx, params):
    if out := _native("image.morphology", ctx, params):
        return out
    g = ctx["image"].gray
    binary = g > 127
    op = params.get("op", "open")
    kernel = int(params.get("kernel", 3))
    result = _morph_binary(binary, op, kernel)
    out = np.where(result, 255, 0).astype(np.uint8)
    return {
        "image": ImageData(out, ctx["image"].name + "·形态学" + op, 1),
        "message": f"完成 {op} 运算（{kernel}×{kernel}），前景占比 {result.mean() * 100:.1f}%",
        "metrics": {"op": op, "kernel": kernel, "foreground_ratio": round(float(result.mean()), 4)},
    }


def connected_components(mask: np.ndarray, min_area: int = 12, limit: int = 10) -> list[dict]:
    h, w = mask.shape
    scale = min(1.0, 320 / max(h, w))
    if scale < 1.0:
        ys = np.linspace(0, h - 1, max(1, int(h * scale))).astype(int)
        xs = np.linspace(0, w - 1, max(1, int(w * scale))).astype(int)
        m = mask[np.ix_(ys, xs)]
        factor = (h / max(1, m.shape[0])) * (w / max(1, m.shape[1]))
    else:
        m, factor = mask, 1.0
    if native.available():
        try:
            return cpp_kernels.connected_components(mask, min_area, limit)
        except (cpp_kernels.NativeUnavailable, ValueError):
            pass
    seen = np.zeros_like(m, dtype=bool)
    found = []
    for y in range(m.shape[0]):
        for x in range(m.shape[1]):
            if not m[y, x] or seen[y, x]:
                continue
            q = deque([(y, x)])
            seen[y, x] = True
            pts = []
            while q:
                cy, cx = q.popleft()
                pts.append((cy, cx))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < m.shape[0] and 0 <= nx < m.shape[1] and m[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            area = len(pts) * factor
            if area < min_area:
                continue
            ys_p = [p[0] for p in pts]
            xs_p = [p[1] for p in pts]
            found.append({
                "area": round(area, 1),
                "bbox": [min(xs_p), min(ys_p), max(xs_p), max(ys_p)],
                "centroid": [round(sum(xs_p) / len(xs_p), 1), round(sum(ys_p) / len(ys_p), 1)],
            })
    found.sort(key=lambda d: d["area"], reverse=True)
    return found[:limit]


@tool("image.blobs", "连通域目标提取", "分割", "对二值/灰度图做 4 邻域连通域标记，输出框选图与面积统计", [
    {"name": "min_area", "type": "number", "default": 20, "min": 1, "desc": "最小目标面积"},
    {"name": "top", "type": "integer", "default": 8, "min": 1, "max": 30, "desc": "最多返回目标数"},
])
def blobs(ctx, params):
    if out := _native("image.blobs", ctx, params):
        return out
    g = ctx["image"].gray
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
        "image": ImageData(base, ctx["image"].name + "·目标框选", 3),
        "message": f"检出 {len(objs)} 个目标，最大面积 {objs[0]['area'] if objs else 0} 像元",
        "metrics": {"count": len(objs), "max_area": objs[0]["area"] if objs else 0, "objects": objs},
    }


@tool("rs.ndvi", "NDVI 植被指数", "遥感", "计算 (NIR-Red)/(NIR+Red)，输出 0–255 灰度图及地物分类占比", [])
def ndvi(ctx, params):
    if out := _native("rs.ndvi", ctx, params):
        return out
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
    denom = nir + red
    valid = np.abs(denom) > 1e-6
    idx = np.zeros_like(nir)
    idx[valid] = (nir[valid] - red[valid]) / denom[valid]
    v = idx[valid]
    ratios = {
        "water": float((v < 0).mean()),
        "bare": float(((v >= 0) & (v < 0.2)).mean()),
        "urban": float(((v >= 0.2) & (v < 0.5)).mean()),
        "vegetation": float((v >= 0.5).mean()),
    }
    out = np.clip((idx + 1) / 2 * 255, 0, 255).astype(np.uint8)
    out[~valid] = 0
    return {
        "image": ImageData(out, nir_img.name + "·NDVI", 1, note=note),
        "message": f"NDVI 均值 {v.mean():.3f}（{note}），植被占比 {ratios['vegetation'] * 100:.1f}%",
        "metrics": {"mean": round(float(v.mean()), 4), "valid_ratio": round(float(valid.mean()), 4),
                    "class_ratio": {k: round(x, 4) for k, x in ratios.items()}, "approximate": approximate},
    }


@tool("rs.ndwi", "NDWI 水体指数", "遥感", "计算 (Green-NIR)/(Green+NIR)，输出 0–255 灰度图与水体占比", [])
def ndwi(ctx, params):
    if out := _native("rs.ndwi", ctx, params):
        return out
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
    denom = green + nir
    valid = np.abs(denom) > 1e-6
    idx = np.zeros_like(green)
    idx[valid] = (green[valid] - nir[valid]) / denom[valid]
    v = idx[valid]
    out = np.clip((idx + 1) / 2 * 255, 0, 255).astype(np.uint8)
    out[~valid] = 0
    return {
        "image": ImageData(out, green_img.name + "·NDWI", 1, note=note),
        "message": f"NDWI 均值 {v.mean():.3f}（{note}），水体候选占比 {(v > 0).mean() * 100:.1f}%",
        "metrics": {"mean": round(float(v.mean()), 4), "water_ratio": round(float((v > 0).mean()), 4),
                    "approximate": approximate},
    }


@tool("rs.false_color", "假彩色合成", "遥感", "利用 NIR/R/G 组合生成标准假彩色影像，突出植被", [])
def false_color(ctx, params):
    if out := _native("rs.false_color", ctx, params):
        return out
    img = ctx["image"]
    sec = ctx.get("secondary")
    if sec is not None and img.bands >= 3:
        rgb = np.stack([sec.gray, img.channel(0), img.channel(1)], axis=-1)
        note = "NIR-R-G 标准假彩色"
    elif img.bands >= 3:
        rgb = img.array[:, :, [1, 0, 2]].copy()
        note = "RGB 通道重排近似假彩色"
    else:
        raise ValueError("假彩色合成需要 RGB 影像（可选配第二张 NIR 波段）")
    return {
        "image": ImageData(rgb, img.name + "·假彩色", 3, note=note),
        "message": f"完成 {note}",
        "metrics": {"mode": note},
    }


@tool("rs.change_detect", "两期影像变化检测", "遥感", "计算两期影像绝对差分并输出变化强度图与主要变化区域", [
    {"name": "percentile", "type": "number", "default": 92, "min": 60, "max": 99, "desc": "显著变化分位阈值"},
])
def change_detect(ctx, params):
    if out := _native("rs.change_detect", ctx, params):
        return out
    before = ctx["image"]
    after = _require_secondary(ctx, "变化检测")
    a, b = before.gray, after.gray
    diff = np.abs(a - b)
    p = float(params.get("percentile", 92))
    thr = max(25.0, float(np.percentile(diff, p)))
    mask = diff >= thr
    regions = connected_components(mask, min_area=20)
    vis = np.clip(diff / max(1.0, diff.max()) * 255, 0, 255).astype(np.uint8)
    return {
        "image": ImageData(vis, before.name + "·变化差分", 1),
        "message": f"平均绝对差 {diff.mean():.1f}，显著变化像元 {mask.mean() * 100:.1f}%，检出 {len(regions)} 个区域",
        "metrics": {"mean_abs_diff": round(float(diff.mean()), 2),
                    "changed_ratio": round(float(mask.mean()), 4),
                    "threshold": round(thr, 1), "regions": regions},
    }


def public_tools() -> list[dict]:
    return [
        {**{k: v for k, v in t.items() if k != "run"},
         "native": t["name"] in cpp_kernels.NATIVE_TOOLS}
        for t in TOOLS.values()
    ]


def get_tool(name: str) -> dict | None:
    return TOOLS.get(name)


def run_tool(name: str, ctx: dict, params: dict | None = None) -> dict:
    entry = TOOLS.get(name)
    if entry is None:
        raise ValueError(f"未知工具：{name}")
    merged = {}
    for spec in entry["params"]:
        if spec["name"] in (params or {}):
            merged[spec["name"]] = params[spec["name"]]
        elif "default" in spec:
            merged[spec["name"]] = spec["default"]
    # 加入未声明的额外参数以便灵活调试，但不允许覆盖已声明默认值
    for k, v in (params or {}).items():
        merged.setdefault(k, v)
    result = entry["run"](ctx, merged)
    result["tool"] = name
    result["label"] = entry["label"]
    result["params"] = merged
    result["preview"] = preview(result["image"].array) if result["image"] is not None else None
    result["backend"] = result.get("backend", "numpy")
    return result
