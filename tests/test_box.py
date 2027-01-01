"""GeoPipe 工具箱与编排智能体单元测试。"""

import base64
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app import batch, benchmark, cpp_kernels, executor, imageio, native, planner, samples, store, tools


class GeoPipeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        executor.HISTORY_FILE = Path(self.tmp.name) / "runs.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_png_roundtrip(self):
        arr = np.array([[[10, 120, 240], [30, 60, 90]], [[200, 10, 20], [0, 255, 0]]], dtype=np.uint8)
        url = imageio.encode_png(arr)
        img = imageio.load_image(base64.b64decode(url.split(",", 1)[1]), "t.png")
        self.assertEqual((img.height, img.width, img.bands), (2, 2, 3))
        np.testing.assert_array_equal(img.array, arr)

    def test_tool_registry_schema(self):
        self.assertGreaterEqual(len(tools.TOOLS), 14)
        for name, t in tools.TOOLS.items():
            self.assertTrue(t["label"])
            self.assertTrue(t["description"])
            for p in t["params"]:
                self.assertIn("name", p)
                self.assertIn("type", p)

    def test_enhance_and_filter_tools(self):
        img = imageio.ImageData(np.full((24, 24), 100, dtype=np.uint8), "base", 1)
        ctx = {"image": img, "secondary": None}
        for name, params in [
            ("image.stats", {}), ("image.stretch_contrast", {"low": 1, "high": 99}),
            ("image.gamma", {"gamma": 0.7}), ("image.equalize", {}),
            ("image.smooth", {"kernel": 3}), ("image.sharpen", {"amount": 1.0}),
            ("image.sobel", {}), ("image.otsu", {}), ("image.morphology", {"op": "open"}),
            ("image.blobs", {"min_area": 1}),
        ]:
            out = tools.run_tool(name, ctx, params)
            self.assertIn("metrics", out)
            self.assertIn("message", out)
        otsu = tools.run_tool("image.otsu", ctx, {})
        self.assertIsNotNone(otsu["image"])

    def test_rs_tools_with_samples(self):
        samples.ensure_samples()
        nir = samples.get_sample_image("scene-nir.png")
        red = samples.get_sample_image("scene-red.png")
        ctx = {"image": nir, "secondary": red}
        ndvi = tools.run_tool("rs.ndvi", ctx, {})
        self.assertGreater(ndvi["metrics"]["class_ratio"]["vegetation"], 0.2)
        self.assertFalse(ndvi["metrics"]["approximate"])

        ndwi = tools.run_tool("rs.ndwi", {"image": samples.get_sample_image("scene-green.png"), "secondary": nir}, {})
        self.assertGreater(ndwi["metrics"]["water_ratio"], 0)

        t2 = samples.get_sample_image("scene-nir-t2.png")
        chg = tools.run_tool("rs.change_detect", {"image": nir, "secondary": t2}, {})
        self.assertGreater(chg["metrics"]["changed_ratio"], 0.01)
        self.assertTrue(chg["metrics"]["regions"])

        fc = tools.run_tool("rs.false_color", {"image": samples.get_sample_image("scene-rgb.png"), "secondary": nir}, {})
        self.assertEqual(fc["image"].bands, 3)

    def test_rule_planner_multi_step_and_params(self):
        p = planner.plan("计算 NDVI 并提取植被区域")
        self.assertEqual([s["tool"] for s in p["steps"]], ["rs.ndvi", "image.otsu", "image.blobs"])
        self.assertEqual(p["source"], "rules")

        p2 = planner.plan("对比度拉伸 2% 到 98% -> 形态学开运算 -> 连通域")
        self.assertEqual(p2["source"], "pipeline_dsl")
        self.assertEqual([s["tool"] for s in p2["steps"]],
                         ["image.stretch_contrast", "image.morphology", "image.blobs"])
        self.assertEqual(p2["steps"][0]["params"]["low"], 2)
        self.assertEqual(p2["steps"][1]["params"]["op"], "open")

        p3 = planner.plan("今天天气怎么样")
        self.assertEqual(p3["steps"], [])

    def test_executor_pipeline_dataflow(self):
        samples.ensure_samples()
        plan = planner.plan("计算 NDVI 并提取植被区域")
        r = executor.execute(plan, samples.get_sample_image("scene-nir.png"),
                             samples.get_sample_image("scene-red.png"))
        self.assertEqual(r["status"], "ok")
        self.assertEqual(len(r["steps"]), 3)
        self.assertTrue(all(s["status"] == "ok" for s in r["steps"]))
        self.assertIsNotNone(r["final_preview"])
        self.assertEqual(r["steps"][2]["tool"], "image.blobs")
        self.assertGreater(r["steps"][2]["metrics"]["count"], 0)

    def test_executor_error_stops_pipeline(self):
        plan = {"query": "test", "source": "explicit",
                "steps": [{"tool": "rs.ndvi", "params": {}}, {"tool": "image.stats", "params": {}}]}
        r = executor.execute(plan, imageio.ImageData(np.zeros((8, 8), dtype=np.uint8), "gray", 1))
        self.assertEqual(r["status"], "error")
        self.assertEqual(len(r["steps"]), 1)
        self.assertIn("NIR 与 Red", r["steps"][0]["message"])


    def test_native_registry(self):
        self.assertTrue(cpp_kernels.NATIVE_TOOLS.issubset(tools.TOOLS.keys()))
        catalog = {t["name"]: t for t in tools.public_tools()}
        self.assertEqual(sum(1 for t in catalog.values() if t["native"]), len(cpp_kernels.NATIVE_TOOLS))
        self.assertIn("available", native.status())

    @unittest.skipUnless(native.available(), "C++ 内核不可用")
    def test_cpp_numpy_parity(self):
        rng = np.random.default_rng(42)
        gray = imageio.ImageData(rng.integers(0, 256, (64, 64), dtype=np.uint8), "g", 1)
        rgb = imageio.ImageData(rng.integers(0, 256, (48, 48, 3), dtype=np.uint8), "rgb", 3)
        binary = imageio.ImageData((rng.random((48, 48)) > 0.6).astype(np.uint8) * 255, "b", 1)
        samples.ensure_samples()
        pairs = [
            (tools.run_tool, "image.stats", {"image": rgb, "secondary": None}, {}),
            (tools.run_tool, "image.stretch_contrast", {"image": rgb, "secondary": None}, {"low": 2, "high": 98}),
            (tools.run_tool, "image.gamma", {"image": rgb, "secondary": None}, {"gamma": 0.7}),
            (tools.run_tool, "image.equalize", {"image": rgb, "secondary": None}, {}),
            (tools.run_tool, "image.smooth", {"image": gray, "secondary": None}, {"kernel": 5}),
            (tools.run_tool, "image.sharpen", {"image": gray, "secondary": None}, {"amount": 1.2}),
            (tools.run_tool, "image.sobel", {"image": gray, "secondary": None}, {}),
            (tools.run_tool, "image.otsu", {"image": gray, "secondary": None}, {}),
            (tools.run_tool, "image.morphology", {"image": binary, "secondary": None}, {"op": "open", "kernel": 3}),
            (tools.run_tool, "image.blobs", {"image": binary, "secondary": None}, {"min_area": 8}),
            (tools.run_tool, "rs.ndvi", {"image": samples.get_sample_image("scene-nir.png"),
                                         "secondary": samples.get_sample_image("scene-red.png")}, {}),
            (tools.run_tool, "rs.ndwi", {"image": samples.get_sample_image("scene-green.png"),
                                         "secondary": samples.get_sample_image("scene-nir.png")}, {}),
            (tools.run_tool, "rs.change_detect", {"image": samples.get_sample_image("scene-nir.png"),
                                                  "secondary": samples.get_sample_image("scene-nir-t2.png")}, {}),
            (tools.run_tool, "rs.false_color", {"image": samples.get_sample_image("scene-rgb.png"),
                                                "secondary": samples.get_sample_image("scene-nir.png")}, {}),
            (tools.run_tool, "rs.false_color", {"image": samples.get_sample_image("scene-rgb.png"),
                                                "secondary": None}, {}),
        ]
        for _, name, ctx, params in pairs:
            token = tools.BACKEND.set("numpy")
            try:
                ref = tools.run_tool(name, ctx, params)
            finally:
                tools.BACKEND.reset(token)
            got = tools.run_tool(name, ctx, params)
            self.assertEqual(got["backend"], "cpp", name)
            self.assertEqual(ref["metrics"], got["metrics"], name)
            if ref["image"] is not None:
                diff = np.abs(ref["image"].array.astype(np.int16) - got["image"].array.astype(np.int16))
                self.assertLessEqual(int(diff.max()), 1, name)

    @unittest.skipUnless(native.available(), "C++ 内核不可用")
    def test_benchmark_consistency(self):
        result = benchmark.run(size=128, repeats=1)
        self.assertTrue(result["available"])
        self.assertGreaterEqual(len(result["results"]), 5)
        for row in result["results"]:
            self.assertTrue(row["match"], row)
            self.assertGreater(row["cpp_ms"], 0)
            self.assertGreater(row["numpy_ms"], 0)

    def test_benchmark_consistency_larger_image(self):
        """回归：256×256 尺寸下 C++/NumPy 仍需逐像素一致。"""
        result = benchmark.run(size=256, repeats=1)
        self.assertTrue(result["available"])
        for row in result["results"]:
            self.assertTrue(row["match"], row)
            self.assertEqual(row["max_pixel_diff"], 0)


class BatchTest(unittest.TestCase):
    def _make_dir(self, tmp: str, count: int = 3) -> Path:
        root = Path(tmp) / "scenes"
        root.mkdir()
        samples.ensure_samples()
        for i in range(count):
            img = samples.get_sample_image("scene-nir.png")
            (root / f"tile-{i}.png").write_bytes(
                base64.b64decode(imageio.encode_png(img.array).split(",", 1)[1]))
        # 一个不支持的文件，应被忽略而非报错
        (root / "ignore.txt").write_text("not an image", encoding="utf-8")
        return root

    def test_discover_images_ignores_unsupported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_dir(tmp)
            files = batch.discover_images(root)
            self.assertEqual(len(files), 3)
            self.assertTrue(all(p.suffix == ".png" for p in files))
        with self.assertRaises(ValueError):
            batch.discover_images(Path(tmp) / "missing")

    def test_run_directory_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_dir(tmp)
            result = batch.run_directory(
                "Sobel 边缘提取", root,
                steps=[{"tool": "image.sobel", "params": {}, "reason": "测试"}],
                secondary_dir=None, out_dir=Path(tmp) / "out", save_images=True,
            )
            self.assertEqual(result["total"], 3)
            self.assertEqual(result["ok"], 3)
            self.assertEqual(result["failed"], 0)
            self.assertEqual(result["steps"], ["image.sobel"])
            for row in result["items"]:
                self.assertEqual(row["status"], "ok")
                self.assertTrue(row["output_file"])
                self.assertTrue((Path(tmp) / "out" / row["output_file"]).is_file())
            md = batch.to_markdown(result)
            self.assertIn("GeoPipe 批量处理清单", md)
            self.assertIn("tile-0.png", md)
            csv_text = batch.to_csv(result)
            self.assertIn("tile-2.png", csv_text)
            self.assertIn("image.sobel", csv_text)

    def test_run_directory_records_single_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_dir(tmp, count=2)
            # 一张损坏影像：状态应为 error 但不中断其余文件
            (root / "tile-1.png").write_bytes(b"broken png")
            result = batch.run_directory(
                "Sobel 边缘提取", root,
                steps=[{"tool": "image.sobel", "params": {}, "reason": "测试"}],
            )
            self.assertEqual(result["total"], 2)
            self.assertEqual(result["ok"], 1)
            self.assertEqual(result["failed"], 1)
            by_name = {r["file"]: r for r in result["items"]}
            self.assertEqual(by_name["tile-0.png"]["status"], "ok")
            self.assertEqual(by_name["tile-1.png"]["status"], "error")
            self.assertTrue(by_name["tile-1.png"]["message"])

    def test_run_directory_requires_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_dir(tmp, count=1)
            with self.assertRaises(ValueError):
                batch.run_directory("完全无关的查询内容zzz", root)


class CliTest(unittest.TestCase):
    def test_cli_commands(self):
        import subprocess
        import sys
        root = Path(__file__).resolve().parent.parent
        out = subprocess.run([sys.executable, "cli.py", "tools", "--native"],
                             cwd=root, capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("rs.false_color", out.stdout)
        self.assertIn("共 14 个工具", out.stdout)

        out = subprocess.run([sys.executable, "cli.py", "plan", "计算 NDVI 并提取植被区域"],
                             cwd=root, capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("rs.ndvi", out.stdout)
        self.assertIn("image.blobs", out.stdout)

        out_png = Path(tempfile.gettempdir()) / "geopipe_cli_test.png"
        out = subprocess.run(
            [sys.executable, "cli.py", "run", "计算 NDVI 并提取植被区域",
             "--sample", "scene-nir.png", "--secondary-sample", "scene-red.png",
             "--out", str(out_png), "--metrics"],
            cwd=root, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("状态：ok", out.stdout)
        self.assertTrue(out_png.is_file() and out_png.stat().st_size > 100)
        out_png.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
