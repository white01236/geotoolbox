# GeoPipe · 小型工具箱与工具编排智能体（遥感 × CV）

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![numpy](https://img.shields.io/badge/numpy-required-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/status-在研原型-orange)

> [在线入口：geopipe-toolbox.app.workbuddy.host ↗](https://geopipe-toolbox.app.workbuddy.host/?sharecode=M4HNK2TNBN) ｜ [GitHub 网站](https://white01236.github.io/geotoolbox/) ｜ ← [返回个人主页](https://white01236.github.io/-white01236.github.io/) ｜ 同系列项目：[CodeLoom](https://github.com/white01236/codeloom) · [GeoKB](https://github.com/white01236/geokb) · [GeoPipe](https://github.com/white01236/geotoolbox) · [DevTrack](https://github.com/white01236/devtrack)

「小型工具箱与工具编排智能体」的可运行骨架：把遥感/CV 处理能力封装成带参数 schema 的工具，由智能体按自然语言自动规划多步流水线、依次执行并传递影像数据流，输出每一步指标、可视化与工具调用轨迹。默认**完全离线**，规则规划器确定性运行，无需大模型 API；计算密集算子已下沉为 **C++ 性能内核**（MSVC / g++ / clang++ 自动编译），无编译器时自动降级到 numpy。

## 快速启动

```bash
git clone https://github.com/white01236/geotoolbox.git
cd geotoolbox
pip install -r requirements.txt
python server.py
```

打开 http://127.0.0.1:8000 （可用 `PORT=8020 python server.py` 换端口）。Windows 用户也可以直接双击 `run.bat` 启动。首次启动会自动生成 6 张合成遥感示例影像（NIR / Red / Green / NIR 第二期 / RGB / 灰度），并自动编译 `cpp/geo_kernels.cpp` 为 `cpp/build/geo_kernels.dll`（Windows）或 `.so`（Linux/macOS），可直接试跑 NDVI、NDWI、变化检测、图像增强与性能基准。Python 运行依赖仅 `numpy`；检测到 `opencv-python` 时自动支持 JPEG/TIFF。

## 工具集（14 个，全部具备 C++ 内核）

| 分类 | 工具 | 说明 | C++ |
| --- | --- | --- | --- |
| 增强 | `image.stretch_contrast`、`image.gamma`、`image.equalize` | 百分比线性拉伸、伽马校正（256 项 LUT）、直方图均衡化 | ✓ |
| 滤波 | `image.smooth`、`image.sharpen` | 分离式滑动窗口均值平滑、Unsharp 锐化 | ✓ |
| 特征 | `image.sobel` | 一阶梯度幅值边缘提取与分位阈值 | ✓ |
| 分割 | `image.otsu`、`image.morphology`、`image.blobs` | Otsu 类间方差、O(1) 滑动计数形态学、4 邻域连通域 BFS | ✓ |
| 遥感 | `rs.ndvi`、`rs.ndwi`、`rs.false_color`、`rs.change_detect` | 植被/水体指数、NIR-R-G 假彩色合成、两期变化检测 | ✓ |
| 分析 | `image.stats` | 尺寸、均值、标准差、极值与 16 段直方图 | ✓ |

## C++ 性能算子

- **源码**：`cpp/geo_kernels.cpp`，仅依赖 C++17 标准库，导出 15 个 C ABI 函数（含假彩色合成），全部 14 个工具均有 C++ 实现；与 numpy 版对齐边界填充、分位线性插值、灰度加权与截断取整语义。
- **自动编译**：`app/native.py` 发现 `GEOPIPE_CXX` → `g++` / `clang++` → Windows Visual Studio `cl.exe`（通过 vswhere 定位，并自动补齐 Windows SDK 的 Include/Lib 路径）；源码比二进制新时自动重编译。
- **透明调用**：`app/cpp_kernels.py` 用 ctypes 桥接 numpy 数组与 C 缓冲区；`tools.py` 优先调用 C++，内核不可用或异常时自动降级 numpy，不影响任何上层 API。每一步执行结果与轨迹都会标注 `backend: "cpp" | "numpy"`。
- **环境变量**：`GEOPIPE_NATIVE=0` 强制纯 numpy；`GEOPIPE_CXX=<path>` 指定编译器；`GEOPIPE_NATIVE_REBUILD=1` 强制重编译。
- **一致性**：单元测试逐算子比对 C++ 与 numpy 的指标与输出像素（最大差 ≤1 灰阶，主要来自浮点求和顺序）；`POST /api/bench` 在合成影像上实测算子内核耗时与逐像素差异。

512×512 灰度影像、各取 3 次最快的纯算子内核参考结果（机器不同会有浮动）：

| 算子 | NumPy | C++ | 加速比 |
| --- | ---: | ---: | ---: |
| `image.gamma` | 10.94 ms | 0.20 ms | 55.8× |
| `image.otsu` | 9.45 ms | 1.26 ms | 7.5× |
| `image.equalize` | 13.09 ms | 2.02 ms | 6.5× |
| `image.stats` | 7.45 ms | 1.31 ms | 5.7× |
| `image.sobel` | 33.45 ms | 9.52 ms | 3.5× |
| `image.smooth` | 12.85 ms | 4.62 ms | 2.8× |
| `image.stretch_contrast` | 20.71 ms | 11.60 ms | 1.8× |
| `image.morphology` | 4.76 ms | 2.69 ms | 1.8× |
| `image.sharpen` | 8.29 ms | 7.01 ms | 1.2× |

> 基准测的是算子核心耗时，不含 PNG 预览编码；前端「C++ 性能基准」按钮可直接复现。若换用 MinGW-w64 或开启 `/arch:AVX2`，大影像卷积与指数计算还能进一步加速。

## 编排方式

1. **自然语言**：如「计算 NDVI 并提取植被区域」→ 自动规划 `rs.ndvi → image.otsu → image.blobs`；「增强对比度后做 Otsu 阈值并提取连通域」→ `image.stretch_contrast → image.otsu → image.blobs`，并从语句中解析 `2% 到 98%`、`gamma 0.7`、`核 5`、`最小面积 50` 等参数。
2. **箭头 DSL**：`对比度拉伸 2% 到 98% -> 形态学开运算 -> 连通域`，精确控制步骤与参数。
3. **手动序列**：在左侧工具目录点击 `＋` 加入序列，按加入顺序执行。
4. **可选 LLM 规划**：配置 `GEOTOOL_LLM_API_KEY`（及可选 `GEOTOOL_LLM_BASE_URL` / `GEOTOOL_LLM_MODEL`）后，模型根据工具 schema 输出 JSON 计划，经工具名校验后执行；失败自动降级到规则规划。

每一步的输出影像自动成为下一步输入（数据流）；`image.stats` 等纯分析工具不改变当前影像。

## 目录结构

```
geotoolbox/
├── server.py            # HTTP API 与静态页面
├── cli.py               # 命令行入口（tools / plan / run / bench）
├── cpp/geo_kernels.cpp  # C++17 性能算子内核（C ABI）
├── cpp/build/           # 自动编译生成的 DLL / SO
├── app/imageio.py       # PNG/PGM/PPM 解码与 PNG 编码
├── app/native.py        # 编译器发现、自动编译与加载
├── app/cpp_kernels.py   # ctypes 封装（numpy ↔ C 缓冲区）
├── app/tools.py         # 工具注册表 + 14 个算子（C++ 优先 + numpy 降级）
├── app/planner.py       # 自然语言/DSL/LLM 规划器
├── app/executor.py      # 流水线执行、后端标记与轨迹历史
├── app/benchmark.py     # C++ / numpy 性能与一致性基准
├── app/samples.py       # 合成遥感示例影像生成
├── data/samples/        # 自动生成的示例影像
├── data/uploads/        # 用户上传影像
├── static/              # 前端工作台（含 C++ 状态与基准面板）
├── tests/test_box.py    # 单元测试（含 C++/numpy 一致性与 CLI 测试）
├── requirements.txt     # 依赖说明
├── run.bat              # Windows 一键启动
├── LICENSE              # MIT
└── README.md
```

## API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 工具数、示例数、规划模式、C++ 内核状态 |
| GET | `/api/native` | C++ 内核版本、编译器、错误信息与支持算子 |
| GET | `/api/tools` | 工具清单、参数 schema 与 `native` 标记 |
| GET | `/api/samples` / `/api/images` | 示例影像 / 已上传影像 |
| POST | `/api/images` | 上传影像入库 |
| POST | `/api/plan` | 只规划不执行 `{query, steps?}` |
| POST | `/api/run` | 规划并执行 `{query, primary?, secondary?, steps?}` |
| POST | `/api/tools/<name>` | 直接调用单个工具 |
| POST | `/api/bench` | 性能与一致性基准 `{size?, repeats?, tool?}` |
| GET | `/api/history` | 最近 50 条执行历史 |

影像引用格式：`{"sample": "scene-nir.png"}`、`{"image_id": "img_xxx"}` 或 `{"data": "data:image/png;base64,..."}`。

## 命令行使用（无需启动 Web 服务）

```bash
python cli.py tools --native
python cli.py plan "计算 NDVI 并提取植被区域"
python cli.py run "计算 NDVI 并提取植被区域" --sample scene-nir.png --secondary-sample scene-red.png --out ndvi.png --metrics
python cli.py run "Sobel 边缘提取" --input ./image.png --out edge.png
python cli.py run "流水线" --step image.gamma:'{"gamma":0.7}' --step image.sobel --sample scene-gray.png --out edge.png
python cli.py bench --size 256 --repeats 3
python cli.py batch "Sobel 边缘提取" --dir ./scenes --pattern "*.png" --out-dir ./results --csv report.csv --report report.md
```

支持 `--input` / `--secondary` 读取本地 PNG/PGM/PPM，或 `--sample` / `--secondary-sample` 使用内置示例影像；`--out` 保存最终结果为 PNG；`--step` 可显式指定工具与 JSON 参数。

### 批量目录处理与结果清单

`batch` 子命令对目录内每张影像执行同一流水线，单张失败不影响后续，并把逐文件结果导出为清单：

```bash
python cli.py batch "计算 NDVI 并提取植被区域" --dir ./scenes-t1 --secondary-dir ./scenes-t2 \
    --out-dir ./results --csv ndvi_report.csv --report ndvi_report.md
```

- `--pattern` 支持文件名通配符（默认 `*`，仅匹配 png/pgm/ppm）；
- `--secondary-dir` 按同名文件配对第二时相影像（变化检测、NDVI 等双输入工具）；
- `--out-dir` 同时保存每张影像的处理结果 PNG；
- `--csv` 导出 Excel 可直接打开的清单（UTF-8 BOM），`--report` 导出 Markdown 报告；
- API 等价入口：`POST /api/batch`，请求体含 `directory`、`query`、`pattern`、`secondary_dir`、`save_images` 等字段，响应内置 `csv` 与 `markdown` 文本。

## 测试

```bash
python -m unittest discover -s tests -v
# 强制纯 numpy 模式跑一遍回归
GEOPIPE_NATIVE=0 python -m unittest discover -s tests -v
```

## 与 Java / 其他语言的衔接方向

Java 可封装为长期运行的服务或 CLI 批处理入口，共享同一份工具 schema 与 JSON 计划格式；C++ 内核也可进一步替换为 GDAL / OpenCV C++ API 以直接读取 GeoTIFF 并启用 SIMD 并行。

## 相关项目

个人主页：[white01236.github.io/-white01236.github.io](https://white01236.github.io/-white01236.github.io/)

同系列在研项目：

- [CodeLoom · 编程学习平台](https://github.com/white01236/codeloom)
- [GeoKB · 个人知识库智能体（遥感 × CV）](https://github.com/white01236/geokb)

