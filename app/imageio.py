"""影像编解码与内存表示：仅依赖 numpy，标准库自研 PNG / PGM / PPM 支持。"""

import base64
import struct
import zlib

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

MAX_PIXELS = 12_000_000
PREVIEW_MAX = 420


class ImageData:
    def __init__(self, array: np.ndarray, name: str = "image", bands: int | None = None,
                 note: str = ""):
        arr = np.asarray(array)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        self.array = arr
        self.name = name
        self.bands = bands if bands is not None else (1 if arr.ndim == 2 else arr.shape[2])
        self.note = note

    @property
    def height(self) -> int:
        return int(self.array.shape[0])

    @property
    def width(self) -> int:
        return int(self.array.shape[1])

    @property
    def gray(self) -> np.ndarray:
        arr = self.array
        if arr.ndim == 2:
            return arr.astype(np.float64)
        if arr.shape[2] == 1:
            return arr[:, :, 0].astype(np.float64)
        return (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float64)

    def channel(self, index: int) -> np.ndarray:
        arr = self.array
        if arr.ndim == 2:
            return arr.astype(np.float64)
        return arr[:, :, min(index, arr.shape[2] - 1)].astype(np.float64)

    def summary(self) -> dict:
        return {"name": self.name, "width": self.width, "height": self.height,
                "bands": self.bands, "pixels": self.width * self.height}


def _unfilter(raw: bytes, width: int, height: int, bpp: int) -> np.ndarray:
    stride = width * bpp
    if len(raw) < height * (stride + 1):
        raise ValueError("PNG 数据不完整")
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    pos = 0
    for y in range(height):
        ftype = raw[pos]
        pos += 1
        line = np.frombuffer(raw[pos:pos + stride], dtype=np.uint8).astype(np.int32)
        pos += stride
        if ftype == 0:
            cur = line
        elif ftype == 1:
            cur = line.copy()
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif ftype == 2:
            cur = (line + prev) & 0xFF
        elif ftype == 3:
            cur = line.copy()
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            cur = line.copy()
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 0xFF
        else:
            raise ValueError(f"不支持的 PNG 滤波类型：{ftype}")
        out[y] = cur.astype(np.uint8)
        prev = cur
    return out


def decode_png(data: bytes) -> np.ndarray:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("不是有效的 PNG 文件")
    pos, width, height, depth, color_type, interlace = 8, 0, 0, 0, 0, 0
    idat = bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if depth != 8 or interlace != 0:
        raise ValueError("仅支持 8-bit 非隔行 PNG")
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color_type)
    if channels is None:
        raise ValueError(f"不支持的 PNG 颜色类型：{color_type}")
    if width * height > MAX_PIXELS:
        raise ValueError("影像过大（上限 1200 万像元）")
    flat = _unfilter(zlib.decompress(bytes(idat)), width, height, channels)
    arr = flat.reshape((height, width, channels))
    if channels == 1:
        return arr[:, :, 0]
    if channels in (2, 4):
        return arr[:, :, :channels - 1]
    return arr[:, :, :3]


def _parse_pnm(data: bytes) -> np.ndarray:
    pos, tokens = 0, []
    while len(tokens) < 4:
        while pos < len(data) and data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while pos < len(data) and data[pos:pos + 1] not in (b"\n", b"\r"):
                pos += 1
            continue
        start = pos
        while pos < len(data) and not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    magic, w, h, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    pos += 1
    channels = 3 if magic == b"P6" else 1
    if maxval != 255 or w * h > MAX_PIXELS:
        raise ValueError("PGM/PPM 仅支持 8-bit 且不超过 1200 万像元")
    arr = np.frombuffer(data[pos:pos + w * h * channels], dtype=np.uint8)
    if arr.size != w * h * channels:
        raise ValueError("PGM/PPM 数据不完整")
    arr = arr.reshape((h, w, channels))
    return arr[:, :, 0] if channels == 1 else arr


def load_image(data: bytes, name: str = "image", note: str = "") -> ImageData:
    if cv2 is not None:
        decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if decoded is not None:
            arr = np.asarray(decoded)
            if arr.ndim == 3:
                # OpenCV 通道序为 BGR(A)，需转回 RGB 保持与手写解码器一致
                if arr.shape[2] == 3:
                    arr = arr[:, :, ::-1]
                elif arr.shape[2] == 4:
                    arr = arr[:, :, [2, 1, 0, 3]][:, :, :3]
            return ImageData(arr, name, note=note)
    if data.startswith(b"\x89PNG"):
        arr = decode_png(data)
    elif data[:2] in (b"P5", b"P6"):
        arr = _parse_pnm(data)
    else:
        raise ValueError("仅支持 PNG / PGM / PPM；安装 opencv-python 后可支持 JPEG/TIFF")
    return ImageData(arr, name, note=note)


def encode_png(arr: np.ndarray) -> str:
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        h, w = a.shape
        color_type, raw = 0, b"".join(b"\x00" + a[y].tobytes() for y in range(h))
    else:
        h, w, c = a.shape
        color_type = 2 if c == 3 else 6
        raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def preview(arr: np.ndarray) -> str:
    a = np.asarray(arr)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    elif a.shape[2] >= 3:
        a = a[:, :, :3]
    else:
        a = np.repeat(a[:, :, :1], 3, axis=2)
    h, w = a.shape[:2]
    scale = min(1.0, PREVIEW_MAX / max(h, w))
    if scale < 1.0:
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        a = a[np.ix_(np.linspace(0, h - 1, nh).astype(int), np.linspace(0, w - 1, nw).astype(int))]
    return encode_png(a.astype(np.uint8))


def decode_data_url(value: str) -> bytes:
    if not value:
        raise ValueError("影像数据为空")
    if "," in value and value.strip().startswith("data:"):
        value = value.split(",", 1)[1]
    return base64.b64decode(value, validate=False)
