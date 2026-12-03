"""第 1 步：成本模型复核 + 择时信号的两种用法对比。

两个问题
--------
1. **成本模型是否重复计算了买入滑点？**
   `config.COST_BUY_SLIP=0.10%` 的假设是「买入价比报价差 0.10%」。但策略的
   买入价就是 T+1 集合竞价的出清价 `open_1`——在集合竞价里以任意高于出清价
   的限价下单，成交价都是出清价，**不存在滑点**。故买入滑点应剔除。
   卖出则不同：以 T+2 收盘价成交需要市价单，确实有冲击成本。

2. **择时信号赚的是「市场 β」还是「打板族的 α」？**
   若择时信号日市场本身涨 +0.86%，那直接买宽基 ETF 也能拿到，且风险低得多。
   必须比较风险调整后收益（夏普/每单位波动收益），否则「打板 + 择时」可能
   只是用高波动换取本可低成本获得的 β。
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

OUT = r"D:\TSP\打板\logs\cost_and_timing.log"
PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
SPLIT = "2024-01-01"

# 成本口径
COST_FULL = (C.COST_BUY_SLIP + C.COST_SELL_SLIP
             + 2 * C.COST_COMMISSION + C.COST_STAMP)      # v6.6 原口径 0.35%
COST_NO_BUY_SLIP = (C.COST_SELL_SLIP
                    + 2 * C.COST_COMMISSION + C.COST_STAMP)  # 剔除买入滑点


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def desc(a: np.ndarray, cost: float) -> dict:
    a = a[np.isfinite(a)]
    if a.size < 2:
        return {"n": int(a.size)}
    sd = float(a.std(ddof=1))
    return {"n": int(a.size), "gross": float(a.mean() * 100),
            "net": float((a.mean() - cost) * 100),
            "sd": float(sd * 100),
            "win": float((a > 0).mean() * 100),
            "t": float(a.mean() / (sd / np.sqrt(a.size))),
            # 每 1% 波动换来的收益（简化夏普，无风险利率记 0）
            "per_sd": float(a.mean() / sd) if sd > 0 else np.nan}


def fm(d: dict) -> str:
    if d.get("n", 0) < 2:
        return f"n={d.get('n', 0)} 不足"
    return (f"n={d['n']:5d} 毛{d['gross']:+7.4f}% 净{d['net']:+7.4f}% "
            f"σ{d['sd']:5.2f}% 胜{d['win']:5.2f}% t={d['t']:+5.2f} "
            f"收益/σ={d['per_sd']:+.3f}")


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()

    log("=" * 70)
    log("问题 1：成本模型复核")
    log("=" * 70)
    log(f"  v6.6 原口径 = 买入滑点 {C.COST_BUY_SLIP:.4f} + 卖出滑点 "
        f"{C.COST_SELL_SLIP:.4f} + 佣金×2 {2 * C.COST_COMMISSION:.4f} "
        f"+ 印花税 {C.COST_STAMP:.4f} = {COST_FULL * 100:.4f}%")
    log(f"  剔除买入滑点后 = 卖出滑点 {C.COST_SELL_SLIP:.4f} + 佣金×2 "
        f"{2 * C.COST_COMMISSION:.4f} + 印花税 {C.COST_STAMP:.4f} "
        f"= {COST_NO_BUY_SLIP * 100:.4f}%")
    log("  理由：买入价取 T+1 集合竞价出清价 open_1，集合竞价以限价参与、"
        "成交价恒为出清价，无滑点。")
    log("  注意：调仓日若涨停开盘封死买不到（一字板）已单独剔除，"
        "不属滑点范畴。")

    # ---------- 数据 ----------
    p = pl.read_parquet(PANEL)
    dead = p.filter(
        (pl.col("open_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
        & (pl.col("low_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
    ).select(["symbol", "date"])
    p = (p.join(dead, on=["symbol", "date"], how="anti")
         .filter(pl.col("open_1") > 0)
         .with_columns((pl.col("close_2") * pl.col("f_2")
                        / (pl.col("open_1") * pl.col("f_1")) - 1).alias("g"))
         .drop_nulls(["g", "F17"]))

    # 市场基线：全市场等权，同窗口（T+1 开盘 → T+2 收盘）
    d = lb.add_forward_fields(dl.load_daily(None))
    d = d.with_columns([
        pl.col("raw_close").rolling_mean(20).over("symbol").alias("_ma20"),
        (pl.col("close_2") * pl.col("f_2")
         / (pl.col("open_1") * pl.col("f_1")) - 1).alias("_m2"),
        (pl.col("close_1") * pl.col("f_1")
         / (pl.col("open_1") * pl.col("f_1")) - 1).alias("_m1"),
    ])
    d = d.with_columns((pl.col("raw_close") / pl.col("_ma20") - 1).alias("F17d"))
    mkt = (d.group_by("date")
           .agg([pl.col("F17d").median().alias("mkt_f17"),
                 pl.col("_m2").mean().alias("mkt_e2"),
                 pl.col("_m1").mean().alias("mkt_e1"),
                 pl.len().alias("n_stock")])
           .drop_nulls(["mkt_f17", "mkt_e2"]).sort("date"))
    log(f"\n  市场基线：{mkt.height} 天，日均 {mkt['n_stock'].mean():.0f} 只，"
        f"T+1开→T+2收 均值 {mkt['mkt_e2'].mean() * 100:+.4f}%")

    sig = p.filter((pl.col("consecutive_limit_ups") == 1)
                   & (pl.col("gap_q") <= 0.10) & (pl.col("gap") < 0))
    sig = sig.join(mkt, on="date", how="left").drop_nulls(["mkt_f17", "mkt_e2"])
    log(f"  信号 {sig.height} 笔 / {sig['date'].n_unique()} 天")

    tr = sig.filter(pl.col("date") < pl.lit(SPLIT).str.to_date())
    te = sig.filter(pl.col("date") >= pl.lit(SPLIT).str.to_date())

    # 训练集选择时阈值
    cut = None
    best = None
    for q in (0.05, 0.10, 0.15, 0.20, 0.30):
        c = float(tr["mkt_f17"].quantile(q))
        a = tr.filter(pl.col("mkt_f17") <= c)["g"].to_numpy()
        if a.size < 200:
            continue
        if best is None or a.mean() > best[1]:
            best = (c, a.mean(), q)
    cut, _, q_sel = best
    log(f"\n  择时阈值（训练选）：市场乖离 <= {cut:.4f}（训练分位 {q_sel:.0%}）")

    # ---------- 问题 2：两种用法 ----------
    log("\n" + "=" * 70)
    log("问题 2：择时信号 — 买打板股 vs 买市场（同一批日子）")
    log("=" * 70)
    for nm, t_ in (("训练", tr), ("测试", te)):
        sel = t_.filter(pl.col("mkt_f17") <= cut)
        if sel.height < 30:
            continue
        days = sel["date"].unique()
        mb = mkt.filter(pl.col("date").is_in(days))
        log(f"\n  【{nm}】信号日 {len(days)} 天")
        log(f"    打板股  {fm(desc(sel['g'].to_numpy(), COST_FULL))}")
        log(f"            （剔除买入滑点）"
            f"{fm(desc(sel['g'].to_numpy(), COST_NO_BUY_SLIP))}")
        log(f"    买市场  {fm(desc(mb['mkt_e2'].to_numpy(), COST_NO_BUY_SLIP))}")
        log(f"    日聚合（打板股每等权持有）"
            f"{fm(desc(sel.group_by('date').agg(pl.col('g').mean())['g'].to_numpy(), COST_NO_BUY_SLIP))}")

    # ---------- 逐年：择时 + 剔除买入滑点 ----------
    log("\n" + "=" * 70)
    log(f"逐年（择时阈值固定 {cut:.4f}，成本 {COST_NO_BUY_SLIP * 100:.3f}%）")
    log("=" * 70)
    log(f"  {'年':<6}{'打板股':>34}{'买市场':>30}")
    for y in sorted(sig["date"].dt.year().unique().to_list()):
        s = sig.filter((pl.col("date").dt.year() == y)
                       & (pl.col("mkt_f17") <= cut))
        if s.height < 20:
            continue
        a = s["g"].to_numpy()
        mb = mkt.filter(pl.col("date").is_in(s["date"].unique()))
        log(f"  {y:<6}{fm(desc(a, COST_NO_BUY_SLIP)):>34}"
            f"{fm(desc(mb['mkt_e2'].to_numpy(), COST_NO_BUY_SLIP)):>30}")

    # ---------- 敏感性：全部信号的毛收益 vs 各成本口径 ----------
    log("\n" + "=" * 70)
    log("成本敏感性总表（毛收益 − 各成本口径）")
    log("=" * 70)
    for nm, t_ in (("全样本", sig), ("训练", tr), ("测试", te)):
        s = t_.filter(pl.col("mkt_f17") <= cut)
        a = s["g"].to_numpy()
        if a.size < 20:
            continue
        g = a.mean() * 100
        log(f"  {nm:<6} 毛{g:+7.4f}%  "
            f"成本0.350%→净{g - 0.35:+7.4f}%  "
            f"0.250%→净{g - 0.25:+7.4f}%  "
            f"0.150%→净{g - 0.15:+7.4f}%  "
            f"0.100%→净{g - 0.10:+7.4f}%")

    # ---------- 极端情形：只买市场 vs 只买打板 ----------
    log("\n" + "=" * 70)
    log("择时信号的价值归因：把「市场 β」与「打板 α」分开")
    log("=" * 70)
    for nm, t_ in (("训练", tr), ("测试", te)):
        sel = t_.filter(pl.col("mkt_f17") <= cut)
        if sel.height < 30:
            continue
        a = sel["g"].to_numpy()
        m = sel["mkt_e2"].to_numpy()
        log(f"  {nm}: 打板毛 {a.mean() * 100:+.4f}% = "
            f"市场β {m.mean() * 100:+.4f}% + α {(a.mean() - m.mean()) * 100:+.4f}%")
        log(f"        打板σ {a.std(ddof=1) * 100:.2f}% vs 市场σ "
            f"{m.std(ddof=1) * 100:.2f}%（分散后）")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
