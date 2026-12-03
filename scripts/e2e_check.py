"""端到端验证：用真实生产链路跑「方向修正 + D3 降 0」的完整状态机回测。

与 ``scripts/window_compare.py`` 的区别
--------------------------------------
window_compare 是**近似复现**：自己重建 z、自己算 TopK、只用到固定标签。
本脚本走**真实生产链路** ``report.build`` —— 含 eps/gap_hat 入场过滤、
`p_fill` 成交概率、E2c 持有状态机、env 门槛。这才是改代码后真正会跑的路径。

做法：运行时 monkeypatch ``factors.FACTOR_DIR`` 与 ``config.DIM_WEIGHTS``，
**不写盘、不改仓库文件**。这样既能验证效果，又不触发 AGENTS.md §5 的改代码限制。

窗口只有 11 天，结果**只作方向参考，不可用于定参**（§11.4）。

产物：``reports/e2e_check.csv``
"""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from limitup import config as C  # noqa: E402
from limitup import factors as fx  # noqa: E402
from limitup import report as rp  # noqa: E402

OUT = f"{C.REPORTS}/e2e_check.csv"

DIR_FIX = {"F09": +1, "F10": +1, "F11": +1, "F13": -1, "F15": -1, "F16": +1,
           "F17": -1, "F18a": -1, "F18b": +1, "F19": +1, "F20": +1,
           "F21": +1, "F22": +1, "F23": -1}

# 只关心这几项汇总，其余字段略过
KEYS = ["信号数", "笔数", "net均值%", "胜率%", "盈亏比", "平均持有天"]


def run_variant(name: str, dirs: dict[str, int] | None,
                w: dict[str, float] | None) -> dict:
    """临时改全局配置 → 跑 → 还原。"""
    old_dir = copy.deepcopy(fx.FACTOR_DIR)
    old_w = copy.deepcopy(C.DIM_WEIGHTS)
    try:
        if dirs:
            fx.FACTOR_DIR.update(dirs)
        if w:
            C.DIM_WEIGHTS.clear()
            C.DIM_WEIGHTS.update(w)
        print(f"\n--- {name} ---", flush=True)
        r = rp.build(verbose=False)
        s = r.get("summary") or {}
        out = {"方案": name}
        for k in KEYS:
            out[k] = s.get(k)
        return out
    finally:
        fx.FACTOR_DIR.clear()
        fx.FACTOR_DIR.update(old_dir)
        C.DIM_WEIGHTS.clear()
        C.DIM_WEIGHTS.update(old_w)


def main() -> None:
    rows = []
    rows.append(run_variant("A 现行", None, None))
    rows.append(run_variant("B 修方向", DIR_FIX, None))
    nod3 = {k: v for k, v in C.DIM_WEIGHTS.items()}
    nod3["D3_sector"] = 0.0
    rows.append(run_variant("E 修方向+D3降0", DIR_FIX, nod3))

    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(OUT)
    print()
    print(t)
    print(f"\n写入 {OUT}")
    print("\n注意：窗口仅 11 天，任何差异都在噪声内（§11.4 样本 <30 日不调参）。"
          "本表只验证「改动不破坏链路」，不作为采纳依据。")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
