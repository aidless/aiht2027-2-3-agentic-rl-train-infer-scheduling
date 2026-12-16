"""Agentic RL 训推协同离散事件仿真（纯 CPU，参数全部显式登记）。

模型（仿真口径，非真实 GPU 时间）：
- 版本号 v 从 0 起。每个训练步（iteration）包含采样+训练两段耗时。
- 同步模式：采样用当前版本 v，训练完成后版本 v+1 才发布给下一步采样；
  故每样本滞后恒为 0（样本版本 == 训练步版本）。
- 异步模式：采样与训练流水线并行。权重更新周期 update_interval 步发布一次
  新版本；采样在途期间版本可推进多个周期，样本滞后 = 训练步版本 - 样本版本。
  滞后上限 max_version_lag 超限的在途样本按策略丢弃并计数（登记参数）。
- 资源配比：总资源归一化为 1.0，infer_share 为推理(采样)占比，
  train_share=1-infer_share；段耗时按占比倒数缩放（资源越少耗时越久）。
每样本记录 (sample_id, weight_version, train_version_at_use, lag)，可追溯断言。
真实「相同训练效果时间」待 GPU 训推阶梯，本模块只产仿真墙钟与滞后分布。
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

# --- 仿真参数登记表（全部显式参数，含假设说明） ---
PARAM_DEFAULTS: dict = {
    "n_iterations": 60,
    "samples_per_iter": 8,
    "sample_time_base": 1.0,      # 单样本采样基础耗时（仿真时间单位）
    "train_time_base": 2.0,       # 每训练步基础耗时
    "update_interval": 3,         # 异步权重发布周期（训练步数）
    "max_version_lag": 4,         # 异步样本滞后上限，超限样本丢弃并计数
    "infer_share": 0.5,           # 资源配比：推理占比，训练占比=1-infer_share
    "seed": 20261216,
}
PARAM_NOTES: dict[str, str] = {
    "sample_time_base": "单样本采样时长，仿真单位；资源按 1/infer_share 缩放",
    "train_time_base": "每训练步训练时长，仿真单位；资源按 1/train_share 缩放",
    "update_interval": "异步模式权重版本发布周期（步）；同步模式恒按步发布",
    "max_version_lag": "异步样本版本滞后上限（版本差），超限丢弃计数",
    "infer_share": "训推总资源归一化为 1.0 后的推理占比，扫描变量",
}


@dataclass
class SampleRecord:
    sample_id: str
    weight_version: int        # 采样时使用的权重版本（可追溯）
    train_version_at_use: int  # 该样本被训练步消费时的当前训练版本
    lag: int                   # train_version_at_use - weight_version

    def to_dict(self) -> dict:
        return {"sample_id": self.sample_id, "weight_version": self.weight_version,
                "train_version_at_use": self.train_version_at_use, "lag": self.lag}


@dataclass
class SimResult:
    mode: str
    params: dict
    wall_time: float = 0.0
    samples: list = field(default_factory=list)     # SampleRecord，含被丢弃样本（标记在 dropped）
    dropped: int = 0
    version_at_end: int = 0

    def lag_stats(self) -> dict:
        lags = [s.lag for s in self.samples]
        if not lags:
            return {"n": 0, "mean": 0.0, "max": 0}
        return {"n": len(lags), "mean": sum(lags) / len(lags), "max": max(lags)}

    def verify_traceability(self) -> bool:
        """可追溯断言：每样本版本非负、滞后恒等式成立、版本不超出终版本。"""
        for s in self.samples:
            if s.weight_version < 0 or s.lag != s.train_version_at_use - s.weight_version:
                return False
            if s.train_version_at_use > self.version_at_end:
                return False
        return True


def _jitter_rng(seed: int, mode: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{mode}".encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def simulate(mode: str, params: dict | None = None) -> SimResult:
    if mode not in ("sync", "async"):
        raise ValueError(f"unknown mode: {mode}")
    prm = {**PARAM_DEFAULTS, **(params or {})}
    if not (0.0 < prm["infer_share"] < 1.0):
        raise ValueError("infer_share must be in (0,1)")
    rng = _jitter_rng(prm["seed"], mode)
    infer_share = float(prm["infer_share"])
    train_share = 1.0 - infer_share
    result = SimResult(mode=mode, params=dict(prm))
    version = 0            # 当前已发布权重版本
    wall = 0.0
    # 异步流水线：用轻量事件队列模拟在途采样。维护「在途样本生成版本」
    # 与「其采样完成时间」；训练步在墙钟上推进，版本按周期发布。
    pending: list[tuple[float, int, str]] = []  # (完成时刻, 生成版本, sample_id)
    seq = 0

    def new_sample_id() -> str:
        nonlocal seq
        seq += 1
        return f"s{seq:05d}"

    for it in range(prm["n_iterations"]):
        # --- 采样段：为本 iteration 生成 samples_per_iter 个样本 ---
        sample_cost = prm["sample_time_base"] / infer_share
        if mode == "sync":
            # 同步：采样用当前版本，采样+训练串行，步末发布新版本
            for _ in range(prm["samples_per_iter"]):
                sid = new_sample_id()
                jitter = 0.9 + 0.2 * rng.random()
                wall += sample_cost * jitter / prm["samples_per_iter"]
                result.samples.append(SampleRecord(sid, version, version, 0))
            wall += (prm["train_time_base"] / train_share) * (0.9 + 0.2 * rng.random())
            version += 1
        else:
            # 异步：先把上轮在途采样完成者入账（滞后按当前版本计），
            # 再发起本轮采样（生成时刻版本为当前已发布版本），随后训练推进并按周期发布。
            ready = [p for p in pending if p[0] <= wall]
            pending = [p for p in pending if p[0] > wall]
            for _, gen_version, sid in ready:
                lag = version - gen_version
                if lag > prm["max_version_lag"]:
                    result.dropped += 1
                    continue
                result.samples.append(SampleRecord(sid, gen_version, version, lag))
            for _ in range(prm["samples_per_iter"]):
                sid = new_sample_id()
                finish = wall + sample_cost * (0.9 + 0.2 * rng.random())
                pending.append((finish, version, sid))
            # 训练段与采样重叠推进：墙钟推进一个训练步耗时，采样在途并行进行
            wall += (prm["train_time_base"] / train_share) * (0.9 + 0.2 * rng.random())
            if (it + 1) % prm["update_interval"] == 0:
                version += 1
    if mode == "async":
        # 收尾：排空在途样本，滞后按最终版本计
        for _, gen_version, sid in sorted(pending):
            lag = version - gen_version
            if lag > prm["max_version_lag"]:
                result.dropped += 1
                continue
            result.samples.append(SampleRecord(sid, gen_version, version, lag))
    result.wall_time = wall
    result.version_at_end = version
    return result


def scan_resource_ratio(mode: str, shares: list[float], params: dict | None = None) -> list[dict]:
    """资源配比扫描：逐个 infer_share 跑仿真，返回墙钟与滞后摘要。"""
    rows = []
    for share in shares:
        prm = {**(params or {}), "infer_share": share}
        r = simulate(mode, prm)
        st = r.lag_stats()
        rows.append({"mode": mode, "infer_share": share,
                     "wall_time": r.wall_time, "lag_mean": st["mean"],
                     "lag_max": st["max"], "n_samples": st["n"], "dropped": r.dropped})
    return rows


def build_report() -> dict:
    base = dict(PARAM_DEFAULTS)
    sync = simulate("sync", base)
    async_ = simulate("async", base)
    scan_shares = [0.25, 0.4, 0.5, 0.6, 0.75]
    return {
        "data_kind": "discrete_event_simulation_cpu_only",
        "params": base,
        "param_notes": PARAM_NOTES,
        "sync": {"wall_time": sync.wall_time, "lag": sync.lag_stats(),
                 "dropped": sync.dropped, "version_at_end": sync.version_at_end,
                 "traceable": sync.verify_traceability()},
        "async": {"wall_time": async_.wall_time, "lag": async_.lag_stats(),
                  "dropped": async_.dropped, "version_at_end": async_.version_at_end,
                  "traceable": async_.verify_traceability()},
        "resource_scan_sync": scan_resource_ratio("sync", scan_shares, base),
        "resource_scan_async": scan_resource_ratio("async", scan_shares, base),
        "limitations": "仿真墙钟为仿真时间单位非真实 GPU 时间；真实相同训练效果时间待 GPU 训推阶梯",
    }
