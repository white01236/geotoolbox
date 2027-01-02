# GeoPipe · CLI 示例流水线手册

> 配套 README「命令行使用」一节的实战篇:六个可直接复制的端到端流水线,覆盖增强→滤波→分割→遥感指数→变化检测→批量处理全场景。
> 所有命令假设在 `geotoolbox/` 目录下执行;示例影像由 `python cli.py tools` 确认可用后自动在 `data/samples/` 生成。

## 场景一:单景影像增强(发布前的可视化调优)

**场景**:影像发暗、对比度弱,需要一步到位调到可发布效果。

```bash
python cli.py run "对比度拉伸 2% 到 98% -> gamma 0.8 -> Unsharp 锐化" \
    --input ./scene.png --out enhanced.png --metrics
```

- 规划器把箭头 DSL 解析为 `image.stretch_contrast → image.gamma → image.sharpen`,并从语句提取 `2%/98%` 与 `0.8`;
- `--metrics` 打印每步尺寸/均值/标准差,确认没有过曝(均值不应贴 255);
- 变体:暗部细节多时 gamma 取 0.6;噪声多的影像把锐化换成 `image.smooth` 核 3。

## 场景二:NDVI 植被分析(双波段输入)

**场景**:标准假彩色 NIR/Red 双输入,输出植被指数图与占比。

```bash
python cli.py run "计算 NDVI 并输出统计与直方图" \
    --sample scene-nir.png --secondary-sample scene-red.png \
    --out ndvi.png --metrics
```

- 规划为 `rs.ndvi → image.stats`;NDVI 工具本身输出 0–255 灰度图与地物分类占比,`image.stats` 补直方图分布;
- **输入约定**:主影像 = NIR 波段,第二影像(`--secondary`) = Red 波段——顺序反了会得到负值为主的图;
- 解读:直方图若呈双峰(水/阴影 vs 植被),说明阈值法可行,可继续接场景四的分割。

## 场景三:水体提取(NDWI → 自动阈值 → 连通域)

**场景**:从假彩色影像中提取水体斑块并统计面积。

```bash
python cli.py run "计算 NDWI -> Otsu 自动阈值 -> 形态学开运算 核 3 -> 连通域 最小面积 50" \
    --sample scene-green.png --secondary-sample scene-nir.png \
    --out water.png --metrics
```

- 规划为 `rs.ndwi → image.otsu → image.morphology → image.blobs`;
- 开运算(先腐蚀后膨胀)去掉小于核 3 的噪点;`最小面积 50` 过滤碎斑;
- 输出的连通域统计含每斑面积——换算真实面积只需乘像元分辨率平方(GeoTIFF 接入后由 `--geo` 元数据自动完成)。

## 场景四:两期影像变化检测(建筑/植被变化)

**场景**:同一区域 t1/t2 两期影像,输出变化强度图与主要变化区。

```bash
python cli.py run "两期影像变化检测 -> 对比度拉伸 2% 到 98% -> Otsu 自动阈值 -> 连通域 最小面积 100" \
    --input ./t1.png --secondary ./t2.png --out changes.png --metrics
```

- 规划为 `rs.change_detect → image.stretch_contrast → image.otsu → image.blobs`;
- 差分图拉伸后 Otsu 阈值,把"变化强度"变成"变化/不变"二值,再框出主要变化斑块;
- 调参要点:虚警多 → 提高 `最小面积` 或先做 `image.smooth`;漏检多 → 拉伸改为 `1% 到 99%` 增强弱变化。

## 场景五:批量目录处理 + 报告(答辩/交付常用)

**场景**:一个目录几十景影像跑同一流水线,产出逐文件清单。

```bash
python cli.py batch "Sobel 边缘提取" --dir ./scenes --pattern "*.png" \
    --out-dir ./results --csv report.csv --report report.md
```

- 单张失败不中断,CSV(UTF-8 BOM,Excel 直接开)记录每张的状态/耗时/后端,Markdown 报告可直接贴周报;
- 双输入流水线用 `--secondary-dir` 按同名文件配对:

```bash
python cli.py batch "计算 NDVI 并提取植被区域" --dir ./nir --secondary-dir ./red \
    --out-dir ./ndvi-results --csv ndvi.csv --report ndvi.md
```

## 场景六:C++/NumPy 性能与一致性基准(汇报"性能优化"证据)

```bash
python cli.py bench --size 512 --repeats 3            # 全部 10 内核
python cli.py bench --size 512 --tool image.otsu      # 单算子细看
```

- 输出每个内核的 C++/NumPy 耗时、加速比与逐像素最大差(应 ≤1 灰阶);
- 512 基准历史基线存在 `data/benchmark-*.json`,改动 C++ 内核后重跑对比,确认无回归;
- 前端工作台的基准面板与该命令同源,可截图入报告。

## 通用参数速查

| 参数 | 作用 |
|------|------|
| `--input` / `--secondary` | 本地 PNG/PGM/PPM 文件 |
| `--sample` / `--secondary-sample` | `data/samples/` 内置示例 |
| `--step 工具名:'{"参数":值}'` | 显式指定步骤,绕过规划器 |
| `--out` | 最终结果保存为 PNG |
| `--metrics` | 打印逐步指标 |
| `--csv` / `--report` / `--out-dir` | 仅 batch:清单与报告 |

## 排错速查

| 现象 | 原因与处理 |
|------|------------|
| `backend` 显示 numpy | 无编译器或 `GEOPIPE_CXX` 未设置;装 MinGW/MSVC 后自动恢复 |
| 双输入工具报波段不足 | 输入顺序反了;NIR 应为主影像 |
| 规划不符合预期 | 改用箭头 DSL 或 `--step` 显式指定 |
| PNG 读取失败 | 仅支持 8-bit RGB/灰度;16-bit 数据先转 8-bit(GeoTIFF 接入后自动处理) |
