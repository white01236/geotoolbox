"""批量目录处理：对目录内影像依次执行同一流水线，并导出结果清单（CSV / Markdown）。

用法（CLI）：
  python cli.py batch "计算 NDVI 并提取植被区域" --dir ./scenes --pattern "*.png" \
      --out-dir ./results --report report.md --csv report.csv
  python cli.py batch "rs.ndvi -> image.otsu" --dir ./scenes --secondary-dir ./scenes-t2

说明：
- 每张影像独立执行完整流水线，单张失败不影响后续，错误写入清单。
- --secondary-dir 提供同名第二时相影像（用于变化检测等双输入工具）。
- 报告中不保存直方图等大数组，只保留标量指标，保证清单可读。
"""

import base64
import csv
import io
import json
import time
from pathlib import Path

from . import executor, imageio, planner, tools

IMAGE_SUFFIXES = (".png", ".pgm", ".ppm")
DEFAULT_PATTERN = "*"


def discover_images(directory: str | Path, pattern: str = DEFAULT_PATTERN) -> list[Path]:
    """按通配符发现目录下的支持影像（png/pgm/ppm），按文件名排序。"""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"目录不存在：{root}")
    pattern = pattern or DEFAULT_PATTERN
    files = [p for p in sorted(root.glob(pattern))
             if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    if not files:
        raise ValueError(f"目录 {root} 下（pattern={pattern}）没有找到支持的影像：{', '.join(IMAGE_SUFFIXES)}")
    return files


def _scalar_metrics(metrics: dict | None) -> dict:
    if not metrics:
        return {}
    return {k: v for k, v in metrics.items() if not isinstance(v, (list, dict))}


def run_directory(query: str, directory: str | Path, pattern: str = DEFAULT_PATTERN,
                  steps: list[dict] | None = None, secondary_dir: str | Path | None = None,
                  out_dir: str | Path | None = None, save_images: bool = False) -> dict:
    """对目录内每张影像执行同一流水线，返回逐文件结果与汇总。"""
    files = discover_images(directory, pattern)
    plan = planner.plan(query, steps)
    if not plan.get("steps"):
        raise ValueError("未能规划出可执行步骤：请改用自然语言关键词、-> 箭头 DSL 或显式 --step")

    sec_root = Path(secondary_dir) if secondary_dir else None
    out_root = Path(out_dir) if out_dir else None
    if save_images and out_root:
        out_root.mkdir(parents=True, exist_ok=True)

    items: list[dict] = []
    for path in files:
        row = {"file": path.name, "status": "ok", "tools": [], "cpp_steps": 0,
               "elapsed_ms": 0, "message": "", "metrics": {}, "output_file": ""}
        try:
            primary = imageio.load_image(path.read_bytes(), path.name)
            secondary = None
            if sec_root:
                sec_path = sec_root / path.name
                if not sec_path.is_file():
                    raise ValueError(f"缺少第二时相影像：{sec_path}")
                secondary = imageio.load_image(sec_path.read_bytes(), sec_path.name)
            t0 = time.perf_counter()
            result = executor.execute(plan, primary, secondary)
            row["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
            row["tools"] = [s["tool"] for s in result["steps"]]
            row["cpp_steps"] = result.get("cpp_steps", 0)
            failed = [s for s in result["steps"] if s["status"] == "error"]
            if failed:
                row["status"] = "error"
                row["message"] = f"{failed[0]['tool']}: {failed[0].get('error', failed[0]['message'])}"
            else:
                last = result["steps"][-1]
                row["metrics"] = _scalar_metrics(last.get("metrics"))
            if save_images and out_root and result.get("final_preview"):
                dest = out_root / f"{path.stem}_result.png"
                dest.write_bytes(base64.b64decode(result["final_preview"].split(",", 1)[1]))
                row["output_file"] = dest.name
        except Exception as exc:  # noqa: BLE001
            row["status"] = "error"
            row["message"] = str(exc)
        items.append(row)

    ok = sum(1 for r in items if r["status"] == "ok")
    return {
        "query": query,
        "plan_source": plan.get("source", "rules"),
        "steps": [s["tool"] for s in plan["steps"]],
        "directory": str(Path(directory)),
        "pattern": pattern,
        "total": len(items),
        "ok": ok,
        "failed": len(items) - ok,
        "items": items,
    }


def to_csv(result: dict) -> str:
    """把批量结果序列化为 CSV 文本（UTF-8 with BOM，便于 Excel 直接打开）。"""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["file", "status", "tools", "cpp_steps", "elapsed_ms", "message", "output_file", "metrics"])
    for row in result["items"]:
        writer.writerow([
            row["file"], row["status"], ">".join(row["tools"]), row["cpp_steps"],
            row["elapsed_ms"], row["message"], row["output_file"],
            json.dumps(row["metrics"], ensure_ascii=False),
        ])
    return "\ufeff" + buffer.getvalue()


def to_markdown(result: dict) -> str:
    """把批量结果整理为 Markdown 清单，适合归档到知识库或周报。"""
    lines = [
        "# GeoPipe 批量处理清单",
        "",
        f"- 查询：{result['query']}（规划来源：{result['plan_source']}）",
        f"- 流水线：{' → '.join(result['steps'])}",
        f"- 目录：`{result['directory']}`（pattern=`{result['pattern']}`）",
        f"- 汇总：共 {result['total']} 张，成功 {result['ok']}，失败 {result['failed']}",
        "",
        "| # | 文件 | 状态 | 工具序列 | C++ 步骤 | 耗时 ms | 输出 | 备注 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, row in enumerate(result["items"], start=1):
        status = "✅" if row["status"] == "ok" else "❌"
        metric_text = "；".join(f"{k}={v}" for k, v in row["metrics"].items())
        note = row["message"] or metric_text or "—"
        lines.append(
            f"| {i} | {row['file']} | {status} | {'→'.join(row['tools'])} | "
            f"{row['cpp_steps']} | {row['elapsed_ms']} | {row['output_file'] or '—'} | {note} |"
        )
    lines.append("")
    return "\n".join(lines)
