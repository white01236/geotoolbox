"""GeoPipe 命令行入口：不启动 Web 服务也能使用工具目录、规划、执行与基准。

示例：
  python cli.py tools
  python cli.py plan "计算 NDVI 并提取植被区域"
  python cli.py run "计算 NDVI 并提取植被区域" --sample scene-nir.png --secondary-sample scene-red.png --out ndvi.png
  python cli.py run "Sobel 边缘提取" --input ./image.png --out edge.png
  python cli.py bench --size 256 --repeats 3
"""

import argparse
import base64
import json
import sys
from pathlib import Path

from app import batch, benchmark, executor, imageio, planner, samples, tools


def _load_arg(path: str | None, sample: str | None, label: str) -> imageio.ImageData:
    if path and sample:
        raise ValueError(f"{label} 只能指定 --input/--secondary 或 --sample/--secondary-sample 之一")
    if path:
        p = Path(path)
        if not p.is_file():
            raise ValueError(f"找不到影像文件：{p}")
        return imageio.load_image(p.read_bytes(), p.name)
    if sample:
        samples.ensure_samples()
        return samples.get_sample_image(sample)
    raise ValueError(f"缺少 {label}")


def cmd_tools(args) -> int:
    rows = [t for t in tools.TOOLS.values() if not args.native or t["name"] in tools.cpp_kernels.NATIVE_TOOLS]
    for t in rows:
        flag = " [C++]" if t["name"] in tools.cpp_kernels.NATIVE_TOOLS else "      "
        print(f"{t['name']:26s}{flag} {t['label']} — {t['description']}")
    print(f"\n共 {len(rows)} 个工具")
    return 0


def cmd_plan(args) -> int:
    result = planner.plan(args.query, _explicit_steps(args.step))
    print(f"规划来源：{result['source']}")
    for idx, step in enumerate(result["steps"], start=1):
        params = json.dumps(step.get("params", {}), ensure_ascii=False)
        print(f"{idx}. {step['tool']} {params}  # {step.get('reason', '')}")
    if not result["steps"]:
        print("未能识别工具意图，可改用 -> 箭头 DSL 或 --step 手动指定。")
    return 0


def _explicit_steps(step_args: list[str] | None) -> list[dict] | None:
    if not step_args:
        return None
    out = []
    for raw in step_args:
        if ":" in raw:
            name, param_str = raw.split(":", 1)
            try:
                params = json.loads(param_str)
            except json.JSONDecodeError as exc:
                raise ValueError(f"工具参数须为 JSON：{raw}") from exc
            if not isinstance(params, dict):
                raise ValueError(f"工具参数须为 JSON 对象：{raw}")
        else:
            name, params = raw, {}
        name = name.strip()
        if name not in tools.TOOLS:
            raise ValueError(f"未知工具：{name}")
        out.append({"tool": name, "params": params, "reason": "命令行显式指定"})
    return out


def cmd_run(args) -> int:
    primary = _load_arg(args.input, args.sample, "主影像")
    secondary = None
    if args.secondary or args.secondary_sample:
        secondary = _load_arg(args.secondary, args.secondary_sample, "第二张影像")
    plan = planner.plan(args.query, _explicit_steps(args.step))
    if not plan["steps"]:
        print("未能识别工具意图；请使用自然语言关键词、-> 箭头 DSL 或 --step。", file=sys.stderr)
        return 2
    result = executor.execute(plan, primary, secondary)
    print(f"状态：{result['status']} · 来源：{result['source']} · 耗时：{result['elapsed_ms']} ms · C++ 步骤：{result.get('cpp_steps', 0)}")
    for step in result["steps"]:
        mark = "OK " if step["status"] == "ok" else "ERR"
        print(f"  [{mark}] {step['tool']} [{step.get('backend', 'numpy')}] {step['elapsed_ms']} ms — {step['message']}")
        if step["status"] == "error":
            print(f"       {step.get('error', '')}", file=sys.stderr)
        if args.metrics and step.get("metrics"):
            brief = {k: v for k, v in step["metrics"].items() if k != "histogram_16"}
            print(f"       指标：{json.dumps(brief, ensure_ascii=False)}")
    preview = result.get("final_preview")
    if preview and args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(preview.split(",", 1)[1]))
        print(f"最终影像已保存：{path.resolve()}")
    elif preview and not args.out:
        print("（未指定 --out，结果未写盘；可用 --out result.png 保存最终影像）")
    return 0 if result["status"] == "ok" else 1


def cmd_batch(args) -> int:
    result = batch.run_directory(
        args.query, args.dir, pattern=args.pattern,
        steps=_explicit_steps(args.step), secondary_dir=args.secondary_dir,
        out_dir=args.out_dir, save_images=bool(args.out_dir),
    )
    print(f"流水线：{' → '.join(result['steps'])} · 目录：{result['directory']}")
    print(f"汇总：共 {result['total']} 张，成功 {result['ok']}，失败 {result['failed']}")
    for row in result["items"]:
        mark = "OK " if row["status"] == "ok" else "ERR"
        note = row["message"] or "；".join(f"{k}={v}" for k, v in row["metrics"].items()) or "-"
        print(f"  [{mark}] {row['file']}  C++×{row['cpp_steps']}  {row['elapsed_ms']} ms  {note}")
    if args.csv:
        Path(args.csv).write_text(batch.to_csv(result), encoding="utf-8")
        print(f"CSV 清单已保存：{Path(args.csv).resolve()}")
    if args.report:
        Path(args.report).write_text(batch.to_markdown(result), encoding="utf-8")
        print(f"Markdown 报告已保存：{Path(args.report).resolve()}")
    if not args.csv and not args.report:
        print(batch.to_markdown(result))
    return 0 if result["failed"] == 0 else 1


def cmd_bench(args) -> int:
    r = benchmark.run(size=args.size, repeats=args.repeats, tool=args.tool)
    if not r["available"]:
        print("C++ 内核不可用：", r["native"].get("error", "未检测到编译器"), file=sys.stderr)
        return 1
    print(f"尺寸 {r['size']}×{r['size']} · 编译器 {r['native'].get('compiler', '')}")
    print(f"{'工具':26s}{'NumPy':>10s}{'C++':>10s}{'加速比':>9s}  一致性")
    for x in r["results"]:
        print(f"{x['tool']:26s}{x['numpy_ms']:8.2f}ms{x['cpp_ms']:8.2f}ms{x['speedup']:8.2f}x  "
              f"{'一致' if x['match'] else '差异 ' + str(x['max_pixel_diff'])}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="GeoPipe 遥感/CV 工具编排命令行")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tools = sub.add_parser("tools", help="列出工具及参数说明")
    p_tools.add_argument("--native", action="store_true", help="仅列出有 C++ 内核的工具")
    p_tools.set_defaults(func=cmd_tools)

    p_plan = sub.add_parser("plan", help="只规划不执行")
    p_plan.add_argument("query", help="自然语言或箭头 DSL")
    p_plan.add_argument("--step", action="append", help="显式工具名或 工具名:JSON参数（可重复）")
    p_plan.set_defaults(func=cmd_plan)

    p_run = sub.add_parser("run", help="规划并执行流水线")
    p_run.add_argument("query", help="自然语言、箭头 DSL 或任意文本（配合 --step）")
    p_run.add_argument("--input", help="主影像文件路径（PNG/PGM/PPM）")
    p_run.add_argument("--secondary", help="第二张影像文件路径")
    p_run.add_argument("--sample", help="内置示例主影像名，如 scene-nir.png")
    p_run.add_argument("--secondary-sample", help="内置示例第二张影像名，如 scene-red.png")
    p_run.add_argument("--step", action="append", help="显式工具名或 工具名:JSON参数（可重复）")
    p_run.add_argument("--out", help="保存最终影像到 PNG 路径")
    p_run.add_argument("--metrics", action="store_true", help="打印每步指标")
    p_run.set_defaults(func=cmd_run)

    p_batch = sub.add_parser("batch", help="批量目录处理并导出结果清单")
    p_batch.add_argument("query", help="自然语言、箭头 DSL 或任意文本（配合 --step）")
    p_batch.add_argument("--dir", required=True, help="待处理影像目录")
    p_batch.add_argument("--pattern", default="*", help="文件名通配符，默认 *（仅匹配 png/pgm/ppm）")
    p_batch.add_argument("--step", action="append", help="显式工具名或 工具名:JSON参数（可重复）")
    p_batch.add_argument("--secondary-dir", help="第二时相影像目录（按同名文件配对）")
    p_batch.add_argument("--out-dir", help="保存每张结果影像到该目录")
    p_batch.add_argument("--csv", help="导出 CSV 清单路径")
    p_batch.add_argument("--report", help="导出 Markdown 报告路径")
    p_batch.set_defaults(func=cmd_batch)

    p_bench = sub.add_parser("bench", help="C++ / NumPy 性能与一致性基准")
    p_bench.add_argument("--size", type=int, default=256)
    p_bench.add_argument("--repeats", type=int, default=3)
    p_bench.add_argument("--tool", help="仅测单个工具")
    p_bench.set_defaults(func=cmd_bench)

    args = parser.parse_args()
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
