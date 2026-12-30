"""生成可复现的合成遥感示例影像，便于开箱即用地试跑工具流水线。"""

import base64
from pathlib import Path

import numpy as np

from . import store
from .imageio import ImageData, encode_png, load_image, preview

SIZE = 64


def _build_scene() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    # 地物模板：水体（左上）、植被（中部与右下）、建成区（右上）、裸土（背景）
    water = (xx < 18) & (yy < 22)
    urban = (xx >= 38) & (yy < 26)
    veg1 = (xx >= 14) & (xx < 36) & (yy >= 24) & (yy < 48)
    veg2 = (xx >= 38) & (yy >= 30) & (yy < 56)

    nir = np.full((SIZE, SIZE), 95.0)
    red = np.full((SIZE, SIZE), 85.0)
    green = np.full((SIZE, SIZE), 88.0)
    nir[water], red[water], green[water] = 28, 22, 96
    nir[urban], red[urban], green[urban] = 115, 120, 118
    nir[veg1 | veg2], red[veg1 | veg2], green[veg1 | veg2] = 205, 48, 70
    # 植被内部纹理
    nir[veg1 | veg2] += rng.integers(-12, 13, (SIZE, SIZE))[veg1 | veg2]
    nir += rng.integers(-5, 6, (SIZE, SIZE))
    red += rng.integers(-4, 5, (SIZE, SIZE))
    green += rng.integers(-4, 5, (SIZE, SIZE))

    # 第二期：把部分植被转为建成区，模拟城市扩张
    changed = (xx >= 14) & (xx < 28) & (yy >= 30) & (yy < 44)
    nir2 = nir.copy()
    red2 = red.copy()
    nir2[changed], red2[changed] = 118, 116

    rgb = np.stack([red, green, np.clip(nir * 0.25, 0, 255)], axis=-1)
    gray = np.clip(0.299 * red + 0.587 * green + 0.114 * nir, 0, 255)
    return {
        "nir": np.clip(nir, 0, 255).astype(np.uint8),
        "red": np.clip(red, 0, 255).astype(np.uint8),
        "green": np.clip(green, 0, 255).astype(np.uint8),
        "nir-t2": np.clip(nir2, 0, 255).astype(np.uint8),
        "rgb": np.clip(rgb, 0, 255).astype(np.uint8),
        "gray": np.clip(gray, 0, 255).astype(np.uint8),
    }


SAMPLE_META = [
    ("nir", "示例 · NIR 近红外波段", "主影像：与 scene-red 配对计算 NDVI；与 scene-nir-t2 做变化检测"),
    ("red", "示例 · Red 红光波段", "配对比对：作为 NDVI 的第二张影像（Red）"),
    ("green", "示例 · Green 绿光波段", "配对比对：作为 NDWI 的 Green 波段"),
    ("nir-t2", "示例 · NIR 第二期", "配对比对：与 scene-nir 做两期变化检测"),
    ("rgb", "示例 · RGB 真彩色", "主影像：增强、锐化、边缘、假彩色与分割演示"),
    ("gray", "示例 · 灰度影像", "主影像：Otsu 阈值、形态学与连通域演示"),
]


def ensure_samples() -> list[dict]:
    store.SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    scenes = _build_scene()
    result = []
    for key, title, note in SAMPLE_META:
        filename = f"scene-{key}.png"
        path = store.SAMPLES_DIR / filename
        if not path.is_file():
            path.write_bytes(base64.b64decode(encode_png(scenes[key]).split(",", 1)[1]))
        img = load_image(path.read_bytes(), title, note=note)
        result.append({
            "id": filename, "title": title, "key": key, "note": note,
            "preview": preview(img.array), "width": img.width, "height": img.height,
            "bands": img.bands,
        })
    return result


def get_sample_image(filename: str) -> ImageData:
    name = Path(filename).name
    path = store.SAMPLES_DIR / name
    if not path.is_file():
        ensure_samples()
    if not path.is_file():
        raise ValueError(f"示例影像不存在：{name}")
    meta = {f"scene-{k}.png": (t, n) for k, t, n in SAMPLE_META}
    title, note = meta.get(name, (name, ""))
    return load_image(path.read_bytes(), title, note=note)
