"""C++ / numpy 后端性能与一致性基准：同一输入、多轮取最小值、逐像素比对。"""

import time

import numpy as np

from . import native, tools
from .imageio import ImageData

BENCH_TOOLS = [
    ("image.smooth", {"kernel": 5}),
    ("image.sharpen", {"amount": 1.2}),
    ("image.sobel", {"percentile": 88}),
    ("image.equalize", {}),
    ("image.otsu", {}),
    ("image.gamma", {"gamma": 0.8}),
    ("image.stretch_contrast", {"low": 2, "high": 98}),
    ("image.morphology", {"op": "open", "kernel": 5}),
    ("image.stats", {}),
    ("rs.false_color", {}),
]


def _make_image(size: int, channels: int = 1) -> ImageData:
    rng = np.random.default_rng(2026)
    arr = rng.integers(0, 256, (size, size), dtype=np.uint8)
    if channels == 3:
        arr = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    return ImageData(arr, f"bench-{size}", channels)


def _time_run(name, ctx, params, backend, repeats=3) -> tuple[float, dict]:
    """仅计算子核心耗时，排除 PNG 预览编码等固定开销。"""
    entry = tools.TOOLS[name]
    merged = {}
    for spec in entry["params"]:
        if spec["name"] in params:
            merged[spec["name"]] = params[spec["name"]]
        elif "default" in spec:
            merged[spec["name"]] = spec["default"]
    token = tools.BACKEND.set(backend)
    best, out = float("inf"), None
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = entry["run"](ctx, merged)
            best = min(best, (time.perf_counter() - t0) * 1000)
    finally:
        tools.BACKEND.reset(token)
    return best, out


def run(size: int = 512, repeats: int = 3, tool: str | None = None) -> dict:
    size = max(64, min(2048, int(size)))
    repeats = max(1, min(10, int(repeats)))
    if not native.available():
        return {"available": False, "size": size, "native": native.status(), "results": []}
    img = _make_image(size, 1)
    ctx = {"image": img, "secondary": None}
    selected = [(n, p) for n, p in BENCH_TOOLS if tool is None or n == tool]
    results = []
    for name, params in selected:
        if name not in tools.TOOLS or name not in tools.cpp_kernels.NATIVE_TOOLS:
            continue
        case_ctx = ({"image": _make_image(size, 3), "secondary": _make_image(size, 1)}
                    if name == "rs.false_color" else ctx)
        py_ms, py_out = _time_run(name, case_ctx, params, "numpy", repeats)
        cpp_ms, cpp_out = _time_run(name, case_ctx, params, "cpp", repeats)
        a, b = py_out["image"], cpp_out["image"]
        if a is None or b is None:
            max_diff = 0
        else:
            max_diff = int(np.abs(a.array.astype(np.int16) - b.array.astype(np.int16)).max())
        same_metrics = py_out["metrics"] == cpp_out["metrics"]
        results.append({
            "tool": name,
            "label": tools.TOOLS[name]["label"],
            "size": f"{size}×{size}",
            "numpy_ms": round(py_ms, 2),
            "cpp_ms": round(cpp_ms, 2),
            "speedup": round(py_ms / max(cpp_ms, 0.01), 2),
            "max_pixel_diff": max_diff,
            "metrics_match": same_metrics,
            "match": max_diff <= 1 and same_metrics,
        })
    return {
        "available": True,
        "size": size,
        "repeats": repeats,
        "native": native.status(),
        "results": results,
    }
