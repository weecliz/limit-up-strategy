"""拆解 F17 效应：是「选股」还是「择时」？

必须拆的原因
------------
此前用 `tr_all["F17"].quantile(0.20)` 定阈值——这是**把 8 年的 F17 汇在
一起算分位**。它同时混了两件事：

1. **日间效应**：某天全市场 20 日乖离都低（市场刚跌过），当天所有信号股
   的 F17 都低，当天买什么都会赚 → 这是**择时**信号。
2. **日内效应**：同一天里，F17 更低的股票比更高的股票赚得多 → 这是
   **选股**信号。

两者都可交易（T 日收盘即可算出），但实现方式完全不同：
    * 择时 → 让不让今天开仓（或今天上多少仓位）
    * 选股 → 今天买哪几只

本脚本分别量化，并各自做样本外检验。

口径
----
信号：首板 & gap_q<=0.10 & gap<0（次日竞价最弱）
出场：E0p（T+1 开盘买 / T+2 收盘卖），成本 0.35%
市场乖离 `mkt_f17`：当日**全市场**（不过滤涨停）F17 的中位数
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import config as C  # noqa: E402

PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
OUT = r"D:\TSP\打板\logs\f17_decompose.log"
COST = 0.0035
SPLIT = "2024-01-01"
RNG = np.random.default_rng(20261202)


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def st(a: np.ndarray, cost: float = COST) -> dict:
    a = a[np.isfinite(a)]
    if a.size < 2:
        return {"n": int(a.size)}
    return {"n": int(a.size), "gross": float(a.mean() * 100),
            "net": float((a.mean() - cost) * 100),
            "win": float((a > 0).mean() * 100),
            "t": float(a.mean() / (a.std(ddof=1) / np.sqrt(a.size)))}


def fm(s: dict) -> str:
    if s.get("n", 0) < 2:
        return f"n={s.get('n', 0)} 样本不足"
    return (f"n={s['n']:5d} 毛{s['gross']:+7.4f}% 净{s['net']:+7.4f}% "
            f"胜{s['win']:5.2f}% t={s['t']:+5.2f}")


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()
    p = pl.read_parquet(PANEL)
    dead = p.filter(
        (pl.col("open_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
        & (pl.col("low_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
    ).select(["symbol", "date"])
    p = p.join(dead, on=["symbol", "date"], how="anti").filter(pl.col("open_1") > 0)
    p = p.with_columns(
        (pl.col("close_2") * pl.col("f_2") / (pl.col("open_1") * pl.col("f_1")) - 1)
        .alias("g")).drop_nulls(["g", "F17"])

    # 全市场当日乖离中位数（用完整日线，不过滤涨停）
    mkt = (p.group_by("date").agg(pl.col("F17").median().alias("mkt_f17"))
           .sort("date"))
    log(f"市场乖离 mkt_f17: {mkt.height} 天，"
        f"中位 {mkt['mkt_f17'].median():.4f}")

    sig = p.filter((pl.col("consecutive_limit_ups") == 1)
                   & (pl.col("gap_q") <= 0.10) & (pl.col("gap") < 0))
    sig = sig.join(mkt, on="date", how="left")
    # 日内 rank：F17 在同日**信号股**中的分位（0=最低），以及全市场 rank
    sig = sig.with_columns([
        ((pl.col("F17").rank("average").over("date") - 0.5)
         / pl.col("F17").count().over("date")).alias("drank"),
        ((pl.col("z_F17").rank("average").over("date") - 0.5)
         / pl.col("z_F17").count().over("date")).alias("zrank"),
    ])
    log(f"信号 {sig.height} 笔 / {sig['date'].n_unique()} 天，"
        f"日均 {sig.height / sig['date'].n_unique():.2f} 笔")

    # ================= A. 日间效应（择时）=================
    log("\n" + "=" * 62)
    log("A. 日间效应：按【当日市场乖离】分桶")
    log("=" * 62)
    day = (sig.group_by("date").agg([
        pl.len().alias("n"), pl.col("g").mean().alias("gr"),
        pl.col("mkt_f17").first()]).sort("date"))
    cuts = [float(day["mkt_f17"].quantile(q)) for q in (0.2, 0.4, 0.6, 0.8)]
    log(f"市场乖离五等分切点 {[round(c, 4) for c in cuts]}")
    b = [-np.inf] + cuts + [np.inf]
    for lo, hi in zip(b, b[1:]):
        s = day.filter((pl.col("mkt_f17") >= lo) & (pl.col("mkt_f17") < hi))
        log(f"  [{lo:7.4f},{hi:7.4f}) 天={s.height:4d} "
            f"当日均收益 {s['gr'].mean() * 100:+7.3f}%")
    log(f"  corr(当日市场乖离, 当日信号收益) = "
        f"{np.corrcoef(day['mkt_f17'].to_numpy(), day['gr'].to_numpy())[0, 1]:+.4f}")

    # ================= B. 日内效应（选股）=================
    log("\n" + "=" * 62)
    log("B. 日内效应：同一天内 F17 更低是否更高收益（只看 n>=3 的天）")
    log("=" * 62)
    sub = sig.filter(pl.col("n") >= 3) if "n" in sig.columns else sig
    cnt = sig.group_by("date").agg(pl.len().alias("n"))
    sub = sig.join(cnt.filter(pl.col("n") >= 3).select("date"), on="date", how="semi")
    log(f"  样本 {sub.height} 笔 / {sub['date'].n_unique()} 天")
    # 日内去均值超额
    exc = sub.with_columns(
        (pl.col("g") - pl.col("g").mean().over("date")).alias("ex"),
        (pl.col("drank") - 0.5).alias("d"))
    log(f"  corr(F17 日内 rank, 收益日内超额) = "
        f"{np.corrcoef(exc['d'].to_numpy(), exc['ex'].to_numpy())[0, 1]:+.4f}")
    for lo, hi, lab in ((0.0, 0.2, "F17 日内最低 20%"),
                        (0.2, 0.4, "F17 日内 20–40%"),
                        (0.4, 0.6, "F17 日内 40–60%"),
                        (0.6, 0.8, "F17 日内 60–80%"),
                        (0.8, 1.01, "F17 日内最高 20%")):
        g = exc.filter((pl.col("drank") >= lo) & (pl.col("drank") < hi))
        if g.height < 30:
            log(f"  {lab:20s} n={g.height} 样本不足")
            continue
        log(f"  {lab:20s} n={g.height:5d} 超额 {g['ex'].mean() * 100:+7.4f}% "
            f"毛 {g['g'].mean() * 100:+7.4f}%")

    # ================= C. 两者合并：纯粹可实施的口径 =================
    log("\n" + "=" * 62)
    log("C. 可实施口径：市场乖离门槛（择时）× 日内 rank 门槛（选股）")
    log("=" * 62)
    tr = sig.filter(pl.col("date") < pl.lit(SPLIT).str.to_date())
    te = sig.filter(pl.col("date") >= pl.lit(SPLIT).str.to_date())
    trd = day.filter(pl.col("date") < pl.lit(SPLIT).str.to_date())
    log(f"  训练 {tr.height} 笔 / 测试 {te.height} 笔")
    log(f"  基线（无过滤）：训练 {fm(st(tr['g'].to_numpy()))}")
    log(f"                  测试 {fm(st(te['g'].to_numpy()))}")

    # 训练集选市场乖离阈值
    best = None
    for q in (0.20, 0.30, 0.40, 0.50, 0.60):
        c = float(trd["mkt_f17"].quantile(q))
        a = st(tr.filter(pl.col("mkt_f17") <= c)["g"].to_numpy())
        if a.get("n", 0) < 300:
            continue
        if best is None or a["gross"] > best[1]["gross"]:
            best = (c, a, q)
    if best:
        c_mkt, _, q_mkt = best
        log(f"\n  择时阈值（训练选）: 市场乖离 <= {c_mkt:.4f}（训练分位 {q_mkt:.0%}）")
        for nm, t_ in (("训练", tr), ("测试", te)):
            sel = t_.filter(pl.col("mkt_f17") <= c_mkt)
            log(f"    {nm} {fm(st(sel['g'].to_numpy()))} "
                f"（留存 {sel.height / t_.height:.1%}，"
                f"{sel['date'].n_unique()}/{t_['date'].n_unique()} 天）")

    # 日内 rank 阈值（训练选）
    best2 = None
    for q in (0.20, 0.30, 0.40, 0.50):
        a = st(tr.filter(pl.col("drank") <= q)["g"].to_numpy())
        if a.get("n", 0) < 200:
            continue
        if best2 is None or a["gross"] > best2["gross"]:
            best2 = a
            q_sel = q
    log(f"\n  选股阈值（训练选）: F17 日内 rank <= {q_sel:.0%}")
    for nm, t_ in (("训练", tr), ("测试", te)):
        sel = t_.filter(pl.col("drank") <= q_sel)
        log(f"    {nm} {fm(st(sel['g'].to_numpy()))}（留存 {sel.height / t_.height:.1%}）")

    if best:
        log(f"\n  两者叠加（市场乖离<={c_mkt:.4f} 且 日内 rank<={q_sel:.0%}）:")
        for nm, t_ in (("训练", tr), ("测试", te)):
            sel = t_.filter((pl.col("mkt_f17") <= c_mkt) & (pl.col("drank") <= q_sel))
            log(f"    {nm} {fm(st(sel['g'].to_numpy()))}（留存 {sel.height / t_.height:.1%}）")

    # ================= D. 仅择时：逐年 + 零假设 =================
    log("\n" + "=" * 62)
    log("D. 仅择时版本的逐年与零假设检验")
    log("=" * 62)
    if best:
        sel = sig.filter(pl.col("mkt_f17") <= c_mkt)
        for y in sorted(sig["date"].dt.year().unique().to_list()):
            a = st(sel.filter(pl.col("date").dt.year() == y)["g"].to_numpy())
            log(f"  {y}: {fm(a)}")
        te_g = te["g"].to_numpy()
        s_te = st(te.filter(pl.col("mkt_f17") <= c_mkt)["g"].to_numpy())
        if s_te.get("n", 0) >= 100:
            draws = np.array([te_g[RNG.integers(0, te_g.size, s_te["n"])].mean()
                              for _ in range(1000)])
            log(f"  测试集零假设：实测毛 {s_te['gross']:+.4f}% "
                f"vs 随机均值 {draws.mean() * 100:+.4f}%，"
                f"随机≥实测概率 {float((draws >= s_te['gross'] / 100).mean() * 100):.1f}%")

    # ================= E. 可执行性 =================
    log("\n" + "=" * 62)
    log("E. 可执行性")
    log("=" * 62)
    if best:
        sel = sig.filter((pl.col("mkt_f17") <= c_mkt) & (pl.col("drank") <= q_sel))
        pd = sel.group_by("date").agg(pl.len().alias("n"))
        log(f"  开仓日 {pd.height} 天（占 {pd.height / sig['date'].n_unique():.1%}），"
            f"日均 {pd['n'].mean():.2f} 笔，最多 {pd['n'].max()} 笔")
        log(f"  超 {C.DEFAULT.n_slots} 份份额的天数 "
            f"{int((pd['n'] > C.DEFAULT.n_slots).sum())}"
            f"（{(pd['n'] > C.DEFAULT.n_slots).mean() * 100:.1f}%）")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
