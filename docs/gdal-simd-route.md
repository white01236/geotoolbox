# GeoPipe · GeoTIFF/GDAL 接入与 SIMD 加速方向评估

> 状态:评估稿 v1(2027-01-02) · 对应代码:`app/imageio.py`(手写 PNG/PNM 解码)、`cpp/geo_kernels.cpp`(15 个 C ABI 内核)、`app/native.py`(自动编译)
> 结论先行:**GeoTIFF 走 rasterio 可选依赖 + 自研无压缩/Deflate 兜底;SIMD 先拿 `-march=native + OpenMP` 的免费收益,intrinsics 只投入控制流重的前三个算子**。

## 一、现状

- **格式**:`imageio.py` 手写解码 PNG(unfilter 全实现)与 PNM,零第三方依赖;输出统一 PNG。**无 GeoTIFF**——目前工具箱处理"影像",但拿不到地理坐标与投影。
- **性能**:14 个工具全部有 C++ 内核(ctypes 直调 numpy 内存),512 基准 10 内核实测加速比 0.98~37.4x;逐算子与 numpy 语义对齐(最大差 ≤1 灰阶)。
- **已有洞察**:加速比低的算子(如灰度拉伸 ~1x)是逐元素运算,numpy 本身已 SIMD 化;加速比高的(连通域 37x)是控制流/指针密集型——这决定了 SIMD 投入方向。

## 二、GeoTIFF / GDAL 接入路线

### 方案 A:rasterio 可选依赖(推荐主力)

```python
# imageio.load_image 新增分支
try:
    import rasterio
    with rasterio.open(io.BytesIO(data)) as src:
        arr = src.read()                      # (bands, h, w) → 转置为 (h, w, bands)
        meta = {"crs": src.crs.to_string() if src.crs else None,
                "bounds": tuple(src.bounds), "nodata": src.nodata}
except ImportError:
    arr, meta = _read_tiff_fallback(data), None   # 自研兜底
```

- 优点:全格式(TIFF/COG/多波段/16bit)、投影元数据免费拿到;`ImageData` 扩展 `geo` 字段后,外接矩形/分类统计等"遥感实战"输出可携带真实坐标系。
- 成本:rasterio wheel ~20MB(含 GDAL 动态库),Windows/Linux 都有官方 wheel;**设为可选依赖**,无安装时给出友好提示,不破坏"默认完全离线零依赖"承诺。

### 方案 B:自研 GeoTIFF 读取(零依赖兜底)

- 只需支持:IFD 解析、无压缩 + Deflate(ZIP)两种压缩、8/16bit、多波段——覆盖 80% 教学/实验用 GeoTIFF。
- 工作量约 300~400 行(现有 `_unfilter` 的同类难度);LZW 与分块存储二期再说。
- 定位:CDN/容器环境装不动 GDAL 时的保底,与 rasterio 输出同一数组布局。

### 方案 C:GDAL Python 绑定(osgeo.gdal)

- 直接用官方绑定,功能最全;但安装体验最差(conda 之外容易踩 ABI 坑),且 API 老派。**有 rasterio 就不选它**——rasterio 本质是 GDAL 的现代封装。

### 输出侧配套

- 保持 PNG 为默认展示格式(前端友好);新增"导出 GeoTIFF"仅在 rasterio 可用时开启,把处理结果写回原 CRS/transform,形成"读入地理 → 处理 → 带坐标导出"闭环。

## 三、SIMD 加速方向

### 层次 1:编译器自动向量化(零代码改动,先做)

- GCC/Clang:`-O2 -march=native`(auto-compile 时按宿主 CPU 加参);MSVC:`/O2 /arch:AVX2`。
- 预期:逐元素算子(stretch/gamma/threshold)在标量版基础上再 2~4x——这些算子目前 numpy 差距小,恰是自动向量化最有效的对象。
- 风险:`-march=native` 产出二进制绑定机器,分发场景要退回 `-mavx2`;`native.py` 加一个探测开关即可。

### 层次 2:多线程并行(性价比最高的第二层)

- 形态学/盒滤波/直方图按行分块 `#pragma omp parallel for`,或 C++17 `std::execution::par`(MSVC 支持好)。
- 8 核机器理论 4~8x,与 SIMD 正交可叠加;连通域这类需要全局扫描的算法要改两遍法(分块局部标签 + 合并),复杂度较高放最后。

### 层次 3:手写 intrinsics(只做 top-3)

- 选择依据 = 现有基准加速比 + 热点占比,候选:**Otsu(直方图统计)、盒滤波分离核、形态学膨胀/腐蚀**(二值图像按 64 位字打包后 AND/OR,8 倍带宽即得)。
- 写法:运行时 `cpuid` 检测 AVX2,`#if defined(__AVX2__)` 双路径,标量版永远保留为回退——与现有"内核不可用自动降级 numpy"的架构一致。
- 明确**不做**:连通域 SIMD 化(控制流太密,37x 收益已够,收益再翻番的工程成本不成比例)。

### 与 numpy 的边界

- 逐元素算子即便 SIMD 化也难拉开与 numpy 的差距(numpy 底层同是 SIMD);**工具箱 C++ 的价值区在"numpy 不擅长的部分":多趟扫描、指针追踪、内存可控**。评估后续算子是否下沉 C++,按此标准筛。

## 四、落地路线图

1. **一周内**:编译参数升级(`-march`/`/arch:AVX2` + OpenMP 盒滤波/形态学),重跑 512 基准对比存档;`bench` 接口加 `compiler_flags` 字段记录优化级别。
2. **两周内**:rasterio 可选依赖接入 + 自研无压缩/Deflate GeoTIFF 兜底;`ImageData.geo` 字段贯通;新增 GeoTIFF 导入端到端测试(16bit 多波段 + nodata)。
3. **按需**:AVX2 intrinsics 改造 Otsu 与形态学;bench 面板区分 scalar/auto-simd/avx2 三档曲线。

## 五、验收清单

- [ ] 同一批 10 内核基准:`-march=native` 版相对现版提速 ≥1.5x(逐元素算子)
- [ ] 盒滤波 OpenMP 8 核:≥4x(512 基准)
- [ ] 无 rasterio 环境:GeoTIFF 提示友好、PNG/PNM 链路零回归(16 测试全过)
- [ ] 有 rasterio 环境:16bit 多波段 GeoTIFF 读入 + 统计/滤波 + 带坐标导出闭环跑通
- [ ] intrinsics 版与标量版逐像素 diff ≤1 灰阶(沿用现有一致性测试)
