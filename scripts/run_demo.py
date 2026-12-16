"""跑训推调度仿真（含资源配比扫描），写 results/demo.json（可复跑）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from schedule_sim import build_report  # noqa: E402


def main() -> None:
    result = build_report()
    out = ROOT / "results" / "demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for mode in ("sync", "async"):
        r = result[mode]
        print(f"{mode}: wall={r['wall_time']:.2f} lag_mean={r['lag']['mean']:.3f} "
              f"lag_max={r['lag']['max']} n={r['lag']['n']} dropped={r['dropped']} "
              f"traceable={r['traceable']}")
    print("scan_async:", [(s["infer_share"], round(s["wall_time"], 1)) for s in result["resource_scan_async"]])
    print(f"-> {out}")


if __name__ == "__main__":
    main()
