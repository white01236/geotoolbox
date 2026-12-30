"""工具编排规划器：自然语言 / DSL → 可执行的工具调用序列（Tool Calling 骨架）。

默认确定性规则规划，零外部依赖；配置 GEOTOOL_LLM_API_KEY 时优先请大模型输出
JSON 计划并做工具名与参数校验，失败自动降级到规则规划。
"""

import json
import os
import re
import urllib.request

from . import tools

# 工具执行的合理依赖顺序：先增强/滤波，再指数/差分，再分割/边缘，后形态学/目标/统计
ORDER = [
    "image.stretch_contrast", "image.gamma", "image.equalize", "image.smooth", "image.sharpen",
    "rs.false_color", "rs.ndvi", "rs.ndwi", "rs.change_detect",
    "image.sobel", "image.otsu", "image.morphology", "image.blobs", "image.stats",
]

RULE_CHAINS = [
    (["ndvi", "归一化植被", "植被指数"], "rs.ndvi"),
    (["ndwi", "水体指数", "归一化水体"], "rs.ndwi"),
    (["变化检测", "变化区域", "两期", "差分", "变化分析"], "rs.change_detect"),
    (["假彩色", "false color", "falsecolor"], "rs.false_color"),
    (["对比度", "拉伸", "增强"], "image.stretch_contrast"),
    (["伽马", "gamma", "提亮", "压暗"], "image.gamma"),
    (["直方图均衡", "均衡化"], "image.equalize"),
    (["去噪", "平滑", "均值滤波", "模糊"], "image.smooth"),
    (["锐化", "清晰化", "unsharp"], "image.sharpen"),
    (["边缘", "sobel", "梯度", "轮廓"], "image.sobel"),
    (["otsu", "阈值", "二值化", "二值"], "image.otsu"),
    (["形态学", "开运算", "闭运算", "膨胀", "腐蚀", "去除小噪点"], "image.morphology"),
    (["连通域", "目标", "斑块", "面积", "计数", "框选"], "image.blobs"),
    (["统计", "均值", "直方图分布", "指标"], "image.stats"),
]

ALIASES = {
    "对比度拉伸": "image.stretch_contrast", "拉伸": "image.stretch_contrast", "增强": "image.stretch_contrast",
    "伽马": "image.gamma", "gamma": "image.gamma", "均衡": "image.equalize", "直方图均衡": "image.equalize",
    "平滑": "image.smooth", "去噪": "image.smooth", "锐化": "image.sharpen",
    "假彩色": "rs.false_color", "ndvi": "rs.ndvi", "ndwi": "rs.ndwi",
    "变化检测": "rs.change_detect", "差分": "rs.change_detect",
    "边缘": "image.sobel", "sobel": "image.sobel",
    "otsu": "image.otsu", "阈值": "image.otsu", "二值": "image.otsu",
    "形态学": "image.morphology", "开运算": "image.morphology", "闭运算": "image.morphology",
    "连通域": "image.blobs", "目标": "image.blobs", "斑块": "image.blobs",
    "统计": "image.stats", "指标": "image.stats",
}


def _extract_params(query: str, tool_name: str) -> dict:
    q = query.lower()
    p: dict = {}
    if tool_name == "image.stretch_contrast":
        m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:到|至|~|-)\s*(\d+(?:\.\d+)?)\s*%", q)
        if m:
            p["low"], p["high"] = float(m.group(1)), float(m.group(2))
    elif tool_name == "image.gamma":
        m = re.search(r"gamma\s*=?\s*([0-9.]+)", q)
        if m:
            p["gamma"] = float(m.group(1))
    elif tool_name in ("image.smooth", "image.morphology"):
        m = re.search(r"(\d+)\s*[x×*]\s*(\d+)", q) or re.search(r"核\s*(\d+)", q)
        if m:
            p["kernel"] = int(m.group(1))
        if tool_name == "image.morphology":
            for word, op in (("开运算", "open"), ("闭运算", "close"), ("膨胀", "dilate"), ("腐蚀", "erode")):
                if word in q:
                    p["op"] = op
                    break
    elif tool_name == "image.sharpen":
        m = re.search(r"强度\s*([0-9.]+)", q)
        if m:
            p["amount"] = float(m.group(1))
    elif tool_name == "image.blobs":
        m = re.search(r"(?:最小面积|面积\s*(?:大于|>=|>))\s*(\d+)", q)
        if m:
            p["min_area"] = int(m.group(1))
    elif tool_name in ("image.sobel", "rs.change_detect"):
        m = re.search(r"(\d+)\s*%分位", q)
        if m:
            p["percentile"] = float(m.group(1))
    return p


def _dsl_plan(query: str) -> list[dict] | None:
    if "->" not in query and "→" not in query:
        return None
    parts = [s.strip().lower() for s in re.split(r"->|→", query) if s.strip()]
    steps = []
    for part in parts:
        name = None
        if part in tools.TOOLS:
            name = part
        else:
            for alias, target in ALIASES.items():
                if alias in part:
                    name = target
                    break
        if name is None:
            raise ValueError(f"无法识别流水线步骤：{part}")
        steps.append({"tool": name, "params": _extract_params(query, name), "reason": f"显式流水线指定 {part}"})
    return steps


def _rule_plan(query: str) -> list[dict]:
    q = query.lower()
    matched = []
    for keywords, name in RULE_CHAINS:
        if any(k in q for k in keywords):
            matched.append(name)
    if not matched:
        return []

    # 指数/差分类任务当提到提取/区域/斑块/目标时，自动续接分割与目标提取
    if any(k in q for k in ("提取", "区域", "斑块", "目标", "面积", "计数", "框选")):
        if any(t.startswith("rs.") for t in matched):
            matched.extend(["image.otsu", "image.blobs"])
        elif "image.otsu" not in matched and "image.sobel" not in matched:
            matched.append("image.otsu")
            matched.append("image.blobs")
    if "去噪点" in q or "小噪点" in q:
        matched.append("image.morphology")

    # 去重并按依赖顺序排列，保证指数先于分割、分割先于目标提取
    unique = list(dict.fromkeys(matched))
    ordered = [t for t in ORDER if t in unique]
    return [{"tool": name, "params": _extract_params(query, name), "reason": "规则匹配自然语言意图"}
            for name in ordered]


def _llm_plan(query: str) -> list[dict] | None:
    api_key = os.environ.get("GEOTOOL_LLM_API_KEY")
    if not api_key:
        return None
    base_url = os.environ.get("GEOTOOL_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("GEOTOOL_LLM_MODEL", "gpt-4o-mini")
    catalog = [{k: t[k] for k in ("name", "description", "params")} for t in tools.public_tools()]
    prompt = (
        "你是遥感影像工具编排器。只能从下列工具中选择，输出 JSON："
        "{\"steps\":[{\"tool\":\"工具名\",\"params\":{},\"reason\":\"原因\"}]}。\n"
        "工具清单：" + json.dumps(catalog, ensure_ascii=False) + "\n"
        "用户输入：" + query
    )
    payload = {"model": model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"].strip()
        text = re.sub(r"^```(?:json)?|```$", "", text).strip()
        parsed = json.loads(text)
        steps = []
        for s in parsed.get("steps", []):
            name = s.get("tool", "")
            if name not in tools.TOOLS:
                continue
            steps.append({"tool": name, "params": s.get("params", {}), "reason": s.get("reason", "LLM 规划")})
        return steps or None
    except Exception:
        return None


def plan(query: str, explicit_steps: list[dict] | None = None) -> dict:
    query = (query or "").strip()
    if not query and not explicit_steps:
        raise ValueError("请输入编排指令或选择工具")

    if explicit_steps:
        steps = []
        for s in explicit_steps:
            name = s.get("tool", "")
            if name not in tools.TOOLS:
                raise ValueError(f"未知工具：{name}")
            steps.append({"tool": name, "params": s.get("params", {}), "reason": "手动指定"})
        return {"query": query, "source": "explicit", "steps": steps}

    if dsl := _dsl_plan(query):
        return {"query": query, "source": "pipeline_dsl", "steps": dsl}

    llm_steps = _llm_plan(query)
    if llm_steps:
        return {"query": query, "source": "llm", "steps": llm_steps}

    steps = _rule_plan(query)
    if not steps:
        return {
            "query": query,
            "source": "rules",
            "steps": [],
            "message": "未识别到可执行的工具意图。试试「增强对比度后做 Otsu 阈值并提取连通域」，或用箭头写流水线：对比度拉伸 -> otsu -> 连通域。",
        }
    return {"query": query, "source": "rules", "steps": steps}
