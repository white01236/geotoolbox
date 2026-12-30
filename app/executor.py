"""流水线执行器：按计划顺序执行工具并传递影像数据流，记录完整调用轨迹。"""

import json
import time
from pathlib import Path

from . import planner, store, tools
from .imageio import ImageData

HISTORY_FILE = store.DATA_DIR / "runs.json"
MAX_HISTORY = 50


def _record(entry: dict) -> None:
    history = load_history()
    history.insert(0, entry)
    store._atomic_write(HISTORY_FILE, json.dumps(history[:MAX_HISTORY], ensure_ascii=False, indent=2))


def load_history() -> list[dict]:
    if not HISTORY_FILE.is_file():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def execute(plan: dict, primary: ImageData, secondary: ImageData | None = None) -> dict:
    steps = plan.get("steps", [])
    if not steps:
        return {
            "query": plan.get("query", ""), "source": plan.get("source", "rules"),
            "message": plan.get("message", "未生成可执行步骤"), "steps": [],
            "final_preview": None, "trace": [], "elapsed_ms": 0,
        }

    ctx = {"image": primary, "secondary": secondary}
    started_all = time.perf_counter()
    results = []
    trace = []
    for idx, step in enumerate(steps, start=1):
        name = step["tool"]
        t0 = time.perf_counter()
        try:
            out = tools.run_tool(name, ctx, step.get("params", {}))
            elapsed = int((time.perf_counter() - t0) * 1000)
            if out["image"] is not None:
                ctx["image"] = out["image"]
            record = {
                "step": idx,
                "tool": name,
                "label": out["label"],
                "params": out["params"],
                "reason": step.get("reason", ""),
                "message": out["message"],
                "metrics": out["metrics"],
                "preview": out["preview"],
                "output": ctx["image"].summary(),
                "elapsed_ms": elapsed,
                "backend": out.get("backend", "numpy"),
                "status": "ok",
            }
            trace.append(f"{idx}. {name}[{out.get('backend', 'numpy')}]({json.dumps(out['params'], ensure_ascii=False)}) → {out['message']}")
        except Exception as exc:  # noqa: BLE001
            elapsed = int((time.perf_counter() - t0) * 1000)
            record = {
                "step": idx, "tool": name, "label": tools.TOOLS[name]["label"],
                "params": step.get("params", {}), "reason": step.get("reason", ""),
                "message": str(exc), "metrics": {}, "preview": None,
                "output": None, "elapsed_ms": elapsed, "backend": "numpy", "status": "error",
            }
            trace.append(f"{idx}. {name} → ERROR: {exc}")
            results.append(record)
            break
        results.append(record)

    total_ms = int((time.perf_counter() - started_all) * 1000)
    final_preview = results[-1]["preview"] if results and results[-1]["status"] == "ok" else None
    response = {
        "query": plan.get("query", ""),
        "source": plan.get("source", "rules"),
        "steps": results,
        "final_preview": final_preview,
        "final_image": ctx["image"].summary(),
        "trace": trace,
        "elapsed_ms": total_ms,
        "cpp_steps": sum(1 for r in results if r.get("backend") == "cpp"),
        "status": "ok" if all(r["status"] == "ok" for r in results) else "error",
    }
    _record({
        "query": response["query"], "source": response["source"],
        "tools": [r["tool"] for r in results], "status": response["status"],
        "elapsed_ms": total_ms,
    })
    return response
