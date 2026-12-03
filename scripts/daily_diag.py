"""大样本诊断：v6.6 入场层的每个过滤条件，在 11.8 万样本上到底加不加分。

背景
----
`daily_only_eval.py` 已算出全池 E0p 净 -0.366%、毛 -0.016%，而经过
gap 带 + eps 过滤后反而更差（-0.475%）。本脚本把每个条件单独拆开，看：
    * gap_q（池内竞价涨幅分位）分层 —— 是不是"追强"错、应该"买弱"
    * eps（预期差）分层 —— eps<0 到底是不是买点
    * score 反向使用 —— Q1 优于 Q5，反向取是否为正
    * 极端组合：只用最有效的单一条件

口径限制（与 daily_only_eval 相同，必须一起披露）
    * 日线打分只有 D2 换手 / D4 位置 / D5 股性（D1 封板 30% / D3 板块 20% /
      D6 资金 10% 缺失）
    * 无 f30 竞价量能过滤、无 10:00 状态机出场（E2a/E2b/E2c 全不做）
    * 真一字封死 6.16% 已剔除
    * 出场固定 E0p = T+1 开盘买 / T+2 收盘卖，成本 0.35%
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import config as C  # noqa: E402

PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
OUT = r"D:\TSP\打板\logs\daily_diag.log"
COST = (C.DEFAULT.commission * 2 + C.DEFAULT.stamp
        + C.DEFAULT.buy_slip + C.DEFAULT.sell_slip)


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def ret(p: pl.DataFrame, gross: bool = False) -> np.ndarray:
    """E0p 口径：``close_2*f_2/(open_1*f_1) - 1``（R-45 复权）。"""
    t = p.filter(pl.col("open_1") > 0).drop_nulls(["close_2", "f_2"])
    if not t.height:
        return np.array([])
    r = (t["close_2"] * t["f_2"] / (t["open_1"] * t["f_1"]) - 1).to_numpy()
    return r if gross else r - COST


def row(name: str, r: np.ndarray, n_ref: float | None = None) -> str:
    a = r[np.isfinite(r)]
    if not a.size:
        return f"{name:34s} 笔数=0"
    s = (f"{name:34s} 笔数={a.size:6d}  均值={a.mean() * 100:+7.3f}%  "
         f"中位={np.median(a) * 100:+7.3f}%  胜率={np.mean(a > 0) * 100:5.2f}%")
    if n_ref:
        s += f"  占比={a.size / n_ref * 100:5.1f}%"
    return s


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()
    p = pl.read_parquet(PANEL)
    log(f"面板 {p.height} 条（已剔除真一字），成本 {COST * 100:.3f}%")

    # 真一字剔除：open_1 >= limit_px_1 且 low_1 也 >= limit_px_1
    ow = p.filter(pl.col("open_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
    dead = ow.filter(pl.col("low_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
    live = p.join(dead.select(["symbol", "date"]), on=["symbol", "date"],
                  how="anti")
    n = live.height
    log(f"可定价样本 {n} 条\n")

    log("=== A. gap_q 分层（池内竞价涨幅分位，0–1）===")
    for lo, hi in ((0, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 0.6),
                   (0.6, 0.8), (0.8, 0.9), (0.9, 1.01)):
        g = live.filter((pl.col("gap_q") >= lo) & (pl.col("gap_q") < hi))
        log("  " + row(f"gap_q [{lo:.2f},{hi:.2f})", ret(g), n))

    log("\n=== B. eps 分层（gap - gap_hat）===")
    for lo, hi in ((-9, -0.05), (-0.05, -0.03), (-0.03, -0.01),
                   (-0.01, 0.0), (0.0, 0.01), (0.01, 0.02), (0.02, 0.05),
                   (0.05, 9)):
        g = live.filter((pl.col("eps") >= lo) & (pl.col("eps") < hi))
        log("  " + row(f"eps [{lo:+.2f},{hi:+.2f})", ret(g), n))

    log("\n=== C. score 池内分位分层（Q1 低分 … Q5 高分）===")
    lay = live.with_columns(
        (((pl.col("score").rank("average").over("date") - 1)
          / pl.col("score").count().over("date").cast(pl.Float64)) * 5)
        .cast(pl.Int32).clip(0, 4).alias("_q"))
    for q in range(5):
        log("  " + row(f"score Q{q + 1}", ret(lay.filter(pl.col("_q") == q)), n))
    rev = lay.filter(pl.col("_q") <= 1)
    fwd = lay.filter(pl.col("_q") >= 3)
    log("  " + row("反向（Q1+Q2，买低分）", ret(rev), n))
    log("  " + row("追强（Q4+Q5，买高分）", ret(fwd), n))

    log("\n=== D. 单一最简策略组合（找有没有任何正收益的子集）===")
    cands = [
        ("全池（不限条件）", live),
        ("gap_q<=0.2（最弱）", live.filter(pl.col("gap_q") <= 0.2)),
        ("gap_q<=0.1（最弱10%）", live.filter(pl.col("gap_q") <= 0.1)),
        ("gap<0（竞价低开）", live.filter(pl.col("gap") < 0)),
        ("gap>0 且 gap_q>=0.9", live.filter((pl.col("gap") > 0)
                                            & (pl.col("gap_q") >= 0.9))),
        ("eps<=0（低于历史中位）", live.filter(pl.col("eps") <= 0)),
        ("eps>=+1%（超预期）", live.filter(pl.col("eps") >= 0.01)),
        ("v6.6 入场层完整过滤", live.filter(
            (pl.col("gap_q") >= C.GAP_Q_LOW) & (pl.col("gap_q") <= C.GAP_Q_HIGH)
            & (pl.col("gap").abs() <= C.GAP_CAP)
            & (pl.col("eps") <= C.EPS_OVERDRAFT))),
    ]
    for name, g in cands:
        log("  " + row(name, ret(g), n))
    log("  " + row("全池 毛收益（无成本）", ret(live, gross=True), n))

    log("\n=== E. 按年 × gap_q<=0.2（若最弱组为正，看是否跨年稳定）===")
    weak = live.filter(pl.col("gap_q") <= 0.2)
    for y in sorted(weak["date"].dt.year().unique().to_list()):
        log("  " + row(f"{y} gap_q<=0.2", ret(weak.filter(
            pl.col("date").dt.year() == y))))

    log("\n=== F. 首板 vs 连板（consecutive_limit_ups）===")
    for k in (1, 2, 3):
        g = (live.filter(pl.col("consecutive_limit_ups") == k)
             if k < 3 else live.filter(pl.col("consecutive_limit_ups") >= 3))
        log("  " + row(f"连板数 = {k}{'+' if k == 3 else ''}", ret(g), n))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
