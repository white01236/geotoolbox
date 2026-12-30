"""C++ 性能算子内核的自动发现、编译与加载。

优先使用 g++ / clang++；Windows 下自动探测 Visual Studio 的 MSVC cl.exe。
若源码更新会自动重编译；无编译器或编译失败时静默降级到 numpy 实现。
环境变量：
  GEOPIPE_NATIVE=0        禁用 C++ 后端，强制使用 numpy
  GEOPIPE_CXX=<path>      指定 C++ 编译器
  GEOPIPE_NATIVE_REBUILD=1 强制重新编译
"""

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CPP_DIR = BASE_DIR / "cpp"
SOURCE = CPP_DIR / "geo_kernels.cpp"
BUILD_DIR = CPP_DIR / "build"
BINARY_NAME = "geo_kernels.dll" if sys.platform == "win32" else "libgeo_kernels.so"
BINARY = BUILD_DIR / BINARY_NAME
CONSOLE_ENCODING = "mbcs" if os.name == "nt" else "utf-8"

_state: dict = {"attempted": False, "lib": None, "status": None}


def _vswhere() -> Path | None:
    found = shutil.which("vswhere.exe")
    if found:
        return Path(found)
    candidates = [
        Path("C:/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe"),
        Path("C:/Program Files/Microsoft Visual Studio/Installer/vswhere.exe"),
    ]
    return next((p for p in candidates if p.is_file()), None)


def _msvc_compiler() -> tuple[Path, Path] | None:
    """返回 (cl.exe, vcvars64.bat)；通过 vswhere 定位 VS 安装目录。"""
    vswhere = _vswhere()
    installs: list[Path] = []
    if vswhere:
        try:
            r = subprocess.run(
                [str(vswhere), "-all", "-products", "*", "-property", "installationPath"],
                capture_output=True, text=True, encoding=CONSOLE_ENCODING, errors="replace", timeout=15,
            )
            installs = [Path(line.strip()) for line in r.stdout.splitlines() if line.strip()]
        except Exception:
            installs = []
    if not installs:
        installs = [
            Path("C:/Program Files/Microsoft Visual Studio/18/Community"),
            Path("C:/Program Files/Microsoft Visual Studio/2022/Community"),
            Path("C:/Program Files/Microsoft Visual Studio/2022/Professional"),
        ]
    for root in installs:
        cls = sorted((root / "VC" / "Tools" / "MSVC").glob("*/bin/Hostx64/x64/cl.exe"), reverse=True)
        vcvars = root / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if cls and vcvars.is_file():
            return cls[0], vcvars
    return None


def _msvc_env(vcvars: Path) -> dict:
    """取得 MSVC 编译环境，并从磁盘补齐 Windows SDK 的 Include/Lib 路径。"""
    r = subprocess.run(
        ["cmd.exe", "/d", "/c", "call", str(vcvars), "&&", "set"],
        capture_output=True, text=True, encoding=CONSOLE_ENCODING, errors="replace", timeout=60,
    )
    env = dict(os.environ)
    for line in r.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k] = v
    # vcvars64.bat 在受限环境下可能无法通过注册表定位 SDK，直接扫描磁盘补齐
    sdk_roots = [
        Path("C:/Program Files (x86)/Windows Kits/10"),
        Path("C:/Program Files/Windows Kits/10"),
    ]
    for sdk_root in sdk_roots:
        lib_root = sdk_root / "Lib"
        if not lib_root.is_dir():
            continue
        versions = sorted((p.name for p in lib_root.iterdir() if (lib_root / p.name / "um" / "x64").is_dir()), reverse=True)
        if not versions:
            continue
        ver = versions[0]
        inc = sdk_root / "Include" / ver
        lib = sdk_root / "Lib" / ver
        for sub in ("um", "ucrt", "shared"):
            if (inc / sub).is_dir():
                env["INCLUDE"] = env.get("INCLUDE", "") + ";" + str(inc / sub)
        for sub in ("um", "ucrt"):
            if (lib / sub / "x64").is_dir():
                env["LIB"] = env.get("LIB", "") + ";" + str(lib / sub / "x64")
        break
    return env


def _compile() -> tuple[bool, str, str]:
    """返回 (成功与否, 编译器标识, 错误信息)。"""
    if not SOURCE.is_file():
        return False, "", f"源码缺失：{SOURCE}"
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cxx_env = os.environ.get("GEOPIPE_CXX", "").strip()
    compiler = Path(cxx_env) if cxx_env else None
    kind = "custom"
    env = dict(os.environ)

    if compiler is None:
        for name in ("g++", "clang++"):
            found = shutil.which(name)
            if found:
                compiler = Path(found)
                kind = name
                break
    if compiler is None and sys.platform == "win32":
        msvc = _msvc_compiler()
        if msvc:
            compiler, vcvars = msvc
            ver = next((part for part in compiler.parts if part.startswith("14.")), "MSVC")
            kind = f"MSVC {ver}"
            env = _msvc_env(vcvars)
    if compiler is None:
        return False, "", "未找到 C++ 编译器（g++ / clang++ / MSVC cl.exe）"

    try:
        if kind == "custom" or compiler.name.lower() in ("g++", "clang++", "clang++.exe", "g++.exe"):
            cmd = [str(compiler), "-O3", "-std=c++17", "-shared", "-fPIC", "-o", str(BINARY), str(SOURCE)]
            cwd = BUILD_DIR
        else:
            # 在 BUILD_DIR 内使用相对输出名，避免路径带空格时 /Fe: 解析问题
            cmd = [str(compiler), "/nologo", "/O2", "/std:c++17", "/utf-8", "/LD", f"/Fe:{BINARY_NAME}", str(SOURCE)]
            cwd = BUILD_DIR
        r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True,
                           text=True, encoding=CONSOLE_ENCODING, errors="replace", timeout=180)
        if r.returncode != 0 or not BINARY.is_file():
            return False, kind, (r.stdout + r.stderr).strip()[-600:]
        return True, kind, ""
    except Exception as exc:  # noqa: BLE001
        return False, kind, str(exc)


def _load_once() -> None:
    if _state["attempted"]:
        return
    _state["attempted"] = True
    if os.environ.get("GEOPIPE_NATIVE", "1") == "0":
        _state["status"] = {"available": False, "disabled": True, "compiler": "",
                            "binary": BINARY_NAME, "version": "", "error": "已通过 GEOPIPE_NATIVE=0 禁用"}
        return
    force = os.environ.get("GEOPIPE_NATIVE_REBUILD", "0") == "1"
    needs_build = force or not BINARY.is_file() or (
        SOURCE.is_file() and BINARY.stat().st_mtime < SOURCE.stat().st_mtime
    )
    compiler = ""
    error = ""
    if needs_build:
        ok, compiler, error = _compile()
        if not ok:
            _state["status"] = {"available": False, "disabled": False, "compiler": compiler,
                                "binary": BINARY_NAME, "version": "", "error": error}
            return
    try:
        lib = ctypes.CDLL(str(BINARY))
        lib.geo_version.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.geo_version.restype = ctypes.c_int
        buf = ctypes.create_string_buffer(64)
        if lib.geo_version(buf, 64) != 0:
            raise RuntimeError("内核版本校验失败")
        _state["lib"] = lib
        _state["status"] = {
            "available": True, "disabled": False,
            "compiler": compiler or "cached",
            "binary": BINARY_NAME,
            "version": buf.value.decode("ascii", "replace"),
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001
        _state["status"] = {"available": False, "disabled": False, "compiler": compiler,
                            "binary": BINARY_NAME, "version": "", "error": f"加载失败：{exc}"}


def lib():
    _load_once()
    return _state["lib"]


def available() -> bool:
    return lib() is not None


def status() -> dict:
    _load_once()
    return dict(_state["status"] or {})


def reload() -> dict:
    """强制重新编译并加载（供调试 / 管理接口使用）。"""
    _state.update({"attempted": False, "lib": None, "status": None})
    _load_once()
    return status()
