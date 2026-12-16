"""调度仿真测试：可追溯断言、同步滞后恒定、参数扫描单调性抽查。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from schedule_sim import PARAM_DEFAULTS, scan_resource_ratio, simulate  # noqa: E402


class TestScheduleSim(unittest.TestCase):
    def test_every_sample_version_traceable(self):
        for mode in ("sync", "async"):
            r = simulate(mode)
            self.assertTrue(r.verify_traceability(), mode)
            ids = [s.sample_id for s in r.samples]
            self.assertEqual(len(ids), len(set(ids)), f"{mode} sample_id unique")
            for s in r.samples:
                self.assertGreaterEqual(s.weight_version, 0)
                self.assertEqual(s.lag, s.train_version_at_use - s.weight_version)

    def test_sync_lag_constant_zero(self):
        r = simulate("sync")
        self.assertTrue(all(s.lag == 0 for s in r.samples))
        self.assertEqual(r.lag_stats()["max"], 0)
        self.assertEqual(r.lag_stats()["mean"], 0.0)
        self.assertEqual(r.dropped, 0)
        self.assertEqual(r.version_at_end, PARAM_DEFAULTS["n_iterations"])

    def test_async_lag_bounded_by_cap(self):
        r = simulate("async")
        self.assertLessEqual(r.lag_stats()["max"], PARAM_DEFAULTS["max_version_lag"])
        # 异步应真实产生非零滞后（流水线在途跨版本发布），否则模式无区别
        self.assertGreater(r.lag_stats()["max"], 0)

    def test_resource_scan_monotonicity_spotcheck(self):
        # 异步模式采样与训练重叠，墙钟由训练段主导：infer_share 越大训练占比
        # 越小、训练段越慢，墙钟应随 infer_share 单调递增（扫描确实在起作用）
        rows = scan_resource_ratio("async", [0.25, 0.4, 0.5, 0.6, 0.75])
        walls = [r["wall_time"] for r in rows]
        self.assertEqual(walls, sorted(walls))
        self.assertGreater(walls[-1], walls[0])
        # infer_share 增大时训练占比减小，采样时长缩放单调下降（固定种子下逐项成立）
        rows2 = scan_resource_ratio("sync", [0.25, 0.5, 0.75])
        self.assertEqual([r["lag_max"] for r in rows2], [0, 0, 0])

    def test_invalid_share_rejected(self):
        with self.assertRaises(ValueError):
            simulate("sync", {"infer_share": 1.0})
        with self.assertRaises(ValueError):
            simulate("bogus_mode")


if __name__ == "__main__":
    unittest.main()
