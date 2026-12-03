"""T+1 约束下的正确收益分解：钱到底在哪一段，能拿到哪一段。

违规警告
--------
上一版 `robustness.py` 里「T+1 开盘买 / T+1 收盘卖」得到净 +1.83%、
t=7.44 —— **违反 A 股 T+1，买入当日不能卖出，该结果作废**（已写入
`AGENTS.md` §2.3 作为硬规则）。

本脚本按 T+1 拆分持有期，逐段看收益落在哪里，并给出**唯一合法**的最短
出场口径：

    买入：T+1 开盘（集合竞价出清价 open_1）
    第 1 段  当日日内   open_1 → close_1   ★ 不可卖，只能看着
    第 2 段  隔夜跳空   close_1 → open_2    ← 最早可卖点是 open_2
    第 3 段  次日日内   open_2 → close_2   （继续持有才拿到）

因此合法策略只有两种最短口径：
    * E1：T+1 开盘买 → T+2 开盘卖（持有 1 天，拿到第 1+2 段）
    * E0p：T+1 开盘买 → T+2 收盘卖（持有 1 天，拿到全部三段）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import config as C  # noqa: E402
from limitup import data_loader as dl  # noqa: E402
from limitup import labels as lb  # noqa: E402

OUT = r"D:\TSP\打板\logs\t1_decompose.log"
PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
SPLIT = "2024-01-01"
CUT = -0.0433
COST = 0.0025       # 剔除买入滑点（买入价=竞价出清价）
N_SLOTS = 5


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def stat(r: np.ndarray, cost: float = COST, label: str = "") -> str:
    r = r[np.isfinite(r)]
    if r.size < 5:
        return f"{label}: n={r.size} 不足"
    sd = r.std(ddof=1)
    return (f"{label}: 天={r.size:4d} 净{(r.mean() - cost) * 100:+7.3f}% "
            f"σ{sd * 100:5.2f}% t={r.mean() / (sd / np.sqrt(r.size)):+5.2f} "
            f"胜{(r > cost).mean() * 100:5.1f}%")


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()

    p = pl.read_parquet(PANEL)
    dead = p.filter(
        (pl.col("open_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
        & (pl.col("low_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
    ).select(["symbol", "date"])
    p = (p.join(dead, on=["symbol", "date"], how="anti")
         .filter(pl.col("open_1") > 0)
         .with_columns([
             # 复权口径统一用 f_1 做分母（T+1 的复权因子）
             (pl.col("close_1") / pl.col("open_1") - 1).alias("seg1_intraday"),
             (pl.col("open_2") * pl.col("f_2") / (pl.col("close_1") * pl.col("f_1"))
              - 1).alias("seg2_overnight"),
             (pl.col("close_2") * pl.col("f_2") / (pl.col("open_2") * pl.col("f_2"))
              - 1).alias("seg3_intraday"),
             # 合法最短出场
             (pl.col("open_2") * pl.col("f_2") / (pl.col("open_1") * pl.col("f_1"))
              - 1).alias("ret_e1"),
             (pl.col("close_2") * pl.col("f_2") / (pl.col("open_1") * pl.col("f_1"))
              - 1).alias("ret_e0p"),
         ])
         .drop_nulls(["ret_e0p", "F17"]))

    d = lb.add_forward_fields(dl.load_daily(None))
    d = d.with_columns(pl.col("raw_close").rolling_mean(20).over("symbol")
                       .alias("_ma20"))
    d = d.with_columns((pl.col("raw_close") / pl.col("_ma20") - 1).alias("F17d"))
    mkt = (d.group_by("date").agg(pl.col("F17d").median().alias("mkt_f17"))
           .drop_nulls().sort("date"))

    sig = (p.filter((pl.col("consecutive_limit_ups") == 1)
                    & (pl.col("gap_q") <= 0.10) & (pl.col("gap") < 0))
           .join(mkt, on="date", how="left").drop_nulls(["mkt_f17"]))
    sel = (sig.filter(pl.col("mkt_f17") <= CUT)
           .sort(["date", "gap_q"]).group_by("date", maintain_order=True)
           .head(N_SLOTS))
    log(f"信号（首板&gap_q<=0.10&gap<0，市场乖离<={CUT}，每日最弱 {N_SLOTS} 只）")
    log(f"  {sel.height} 笔 / {sel['date'].n_unique()} 天，"
        f"全期 {sig['date'].n_unique()} 个交易日中占 "
        f"{sel['date'].n_unique() / sig['date'].n_unique():.1%}")

    # ---------- 收益分段分解 ----------
    log("\n" + "=" * 70)
    log("收益分段：钱在哪一段？（逐笔均值，未扣成本）")
    log("=" * 70)
    day = (sel.group_by("date").agg([
        pl.col("seg1_intraday").mean().alias("s1"),
        pl.col("seg2_overnight").mean().alias("s2"),
        pl.col("seg3_intraday").mean().alias("s3"),
        pl.col("ret_e1").mean().alias("e1"),
        pl.col("ret_e0p").mean().alias("e0p"),
        pl.len().alias("n")]).sort("date"))
    log(f"  第1段 当日日内 open_1→close_1 ★不可卖 "
        f"{day['s1'].mean() * 100:+7.4f}%")
    log(f"  第2段 隔夜跳空 close_1→open_2        "
        f"{day['s2'].mean() * 100:+7.4f}%")
    log(f"  第3段 次日日内 open_2→close_2        "
        f"{day['s3'].mean() * 100:+7.4f}%")
    log(f"  ---")
    log(f"  E1 （1+2）T+2 开盘卖 = 最早合法出场   "
        f"{day['e1'].mean() * 100:+7.4f}%")
    log(f"  E0p（1+2+3）T+2 收盘卖               "
        f"{day['e0p'].mean() * 100:+7.4f}%")
    log(f"\n  ★ 第 1 段的 {day['s1'].mean() * 100:+.3f}% 不可得；"
        f"实际能拿到的 E1 只有 {day['e1'].mean() * 100:+.3f}%")

    # ---------- 合法口径的完整检验 ----------
    for col, name in (("e1", "E1 T+2开盘卖（最早合法）"),
                      ("e0p", "E0p T+2收盘卖")):
        log("\n" + "=" * 70)
        log(f"{name}")
        log("=" * 70)
        log(f"  {stat(day[col].to_numpy(), label='全样本')}")
        for nm, lo, hi in (("训练", "2019-01-01", SPLIT),
                           ("测试", SPLIT, "2030-01-01")):
            t = day.filter((pl.col("date") >= pl.lit(lo).str.to_date())
                           & (pl.col("date") < pl.lit(hi).str.to_date()))
            log(f"  {stat(t[col].to_numpy(), label=nm)}")
        r = day[col].to_numpy()
        srt = np.sort(r)[::-1]
        for k in (3, 5, 10):
            if k < srt.size:
                log(f"    剔除最好 {k:2d} 天 {stat(srt[k:])}")

    # ---------- 逐年 ----------
    log("\n" + "=" * 70)
    log("逐年（E0p 合法口径）")
    log("=" * 70)
    for y in sorted(day["date"].dt.year().unique().to_list()):
        t = day.filter(pl.col("date").dt.year() == y)
        log(f"  {y}: {stat(t['e0p'].to_numpy(), label='')}")

    # ---------- 对照：不加择时 ----------
    log("\n" + "=" * 70)
    log("对照：不加择时门槛，只做「首板+弱开」")
    log("=" * 70)
    base = (sig.sort(["date", "gap_q"]).group_by("date", maintain_order=True)
            .head(N_SLOTS).group_by("date")
            .agg([pl.col("ret_e1").mean().alias("e1"),
                  pl.col("ret_e0p").mean().alias("e0p")]).sort("date"))
    log(f"  {stat(base['e1'].to_numpy(), label='E1 ')}")
    log(f"  {stat(base['e0p'].to_numpy(), label='E0p')}")

    # ---------- 全市场基线 ----------
    log("\n" + "=" * 70)
    log("全市场基线（同窗口等权，用于算超额）")
    log("=" * 70)
    d = d.with_columns([
        (pl.col("open_2") * pl.col("f_2")
         / (pl.col("open_1") * pl.col("f_1")) - 1).alias("_m_e1"),
        (pl.col("close_2") * pl.col("f_2")
         / (pl.col("open_1") * pl.col("f_1")) - 1).alias("_m_e0p"),
    ])
    mb = (d.group_by("date").agg([pl.col("_m_e1").mean().alias("m_e1"),
                                 pl.col("_m_e0p").mean().alias("m_e0p")])
          .drop_nulls().sort("date"))
    day = day.join(mb, on="date", how="left")
    day = day.with_columns([(pl.col("e1") - pl.col("m_e1")).alias("x1"),
                            (pl.col("e0p") - pl.col("m_e0p")).alias("x0p")])
    log(f"  市场同期 E1  {mb['m_e1'].mean() * 100:+.4f}%  "
        f"E0p {mb['m_e0p'].mean() * 100:+.4f}%")
    log(f"  策略超额 E1  {day['x1'].mean() * 100:+.4f}%  "
        f"E0p {day['x0p'].mean() * 100:+.4f}%")
    for nm, lo, hi in (("训练", "2019-01-01", SPLIT),
                       ("测试", SPLIT, "2030-01-01")):
        t = day.filter((pl.col("date") >= pl.lit(lo).str.to_date())
                       & (pl.col("date") < pl.lit(hi).str.to_date()))
        log(f"  {nm} 超额 E1 {stat(t['x1'].to_numpy(), cost=0.0, label='')}")
        log(f"  {nm} 超额 E0p {stat(t['x0p'].to_numpy(), cost=0.0, label='')}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
