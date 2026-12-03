"""组合过滤的严格验证：把 F17 / 换手率 / 市值 三个过滤器叠加起来检验。

上一步 `failure_analysis.py` 发现三个强单调特征：
    * F17（价格位置）  低 → 净 +1.19%，高 → 净 -1.11%
    * turnover_rate    低 → 净 +0.97%，高 → 净 -0.68%
    * F10（对数市值）  小 → 净 +0.52%，大 → 净 -0.19%

但单特征分桶是**在同一份数据上挑出来的**，必须防三种偏差：
1. 选择偏差       → 滚动前推：每年只用此前数据定阈值，再在该年验证
2. 多重比较       → 零假设对照：随机抽同样笔数 1000 次，看实测分位
3. 过拟合笔数少   → 要求每个子集在测试集 ≥ 300 笔

另外检查可执行性：日均笔数是否受 5 份份额约束。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import config as C  # noqa: E402

PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
OUT = r"D:\TSP\打板\logs\combo_validate.log"
COST = 0.0035
SPLIT = "2024-01-01"
RNG = np.random.default_rng(20261202)


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def stat(a: np.ndarray, cost: float = COST) -> dict:
    a = a[np.isfinite(a)]
    if a.size < 2:
        return {"n": int(a.size)}
    return {"n": int(a.size), "gross": float(a.mean() * 100),
            "net": float((a.mean() - cost) * 100),
            "win": float((a > 0).mean() * 100),
            "t": float(a.mean() / (a.std(ddof=1) / np.sqrt(a.size)))}


def fmt(s: dict) -> str:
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
        .alias("g"))
    p = p.drop_nulls(["g", "F17", "turnover_rate", "F10"])

    SIG = ((pl.col("consecutive_limit_ups") == 1)
           & (pl.col("gap_q") <= 0.10) & (pl.col("gap") < 0))
    base = p.filter(SIG)
    tr_all = base.filter(pl.col("date") < pl.lit(SPLIT).str.to_date())
    te_all = base.filter(pl.col("date") >= pl.lit(SPLIT).str.to_date())
    log(f"信号样本 {base.height}；训练(<{SPLIT}) {tr_all.height}，测试 {te_all.height}")

    # ---------- 1. 单特征阈值（训练集定，测试集验）----------
    log("\n=== 1. 单特征最优阈值（训练集选、测试集验）===")
    single = []
    for f in ("F17", "turnover_rate", "F10", "F09"):
        best = None
        for q in (0.10, 0.20, 0.30, 0.40, 0.50):
            cut = float(tr_all[f].quantile(q))
            trs = stat(tr_all.filter(pl.col(f) <= cut)["g"].to_numpy())
            tes = stat(te_all.filter(pl.col(f) <= cut)["g"].to_numpy())
            if trs.get("n", 0) < 300:
                continue
            if best is None or trs["gross"] > best[1]["gross"]:
                best = (cut, trs, tes, q)
        if best:
            cut, trs, tes, q = best
            log(f"  {f:14s} 训练最优 分位<={q:.0%}（{cut:.4f}）")
            log(f"      训练 {fmt(trs)}")
            log(f"      测试 {fmt(tes)}")
            single.append((f, cut, q, trs, tes))

    # ---------- 2. 组合过滤 ----------
    log("\n=== 2. 组合过滤（阈值来自训练集单特征最优）===")
    cut = {f: c for f, c, *_ in single}
    combos = [
        ("F17 only", [("F17", cut.get("F17", 0.15))]),
        ("turnover only", [("turnover_rate", cut.get("turnover_rate", 8.0))]),
        ("F17 + turnover", [("F17", cut.get("F17", 0.15)),
                            ("turnover_rate", cut.get("turnover_rate", 8.0))]),
        ("F17 + turnover + F10", [("F17", cut.get("F17", 0.15)),
                                  ("turnover_rate", cut.get("turnover_rate", 8.0)),
                                  ("F10", cut.get("F10", 4.0))]),
    ]
    rows = []
    for name, conds in combos:
        e = pl.lit(True)
        for f, c in conds:
            e = e & (pl.col(f) <= c)
        trs = stat(tr_all.filter(e)["g"].to_numpy())
        tes = stat(te_all.filter(e)["g"].to_numpy())
        log(f"  {name}")
        log(f"      训练 {fmt(trs)}")
        log(f"      测试 {fmt(tes)}")
        rows.append((name, trs, tes, conds))

    # ---------- 3. 零假设：训练选出的组合在测试集是否显著 ----------
    log("\n=== 3. 零假设对照（测试集随机抽同笔数 1000 次）===")
    te_g = te_all["g"].to_numpy()
    for name, trs, tes, conds in rows:
        if tes.get("n", 0) < 100:
            log(f"  {name}: 测试笔数 {tes.get('n')} 不足，跳过")
            continue
        n = tes["n"]
        draws = np.array([te_g[RNG.integers(0, te_g.size, n)].mean()
                          for _ in range(1000)])
        pctl = float((draws >= tes["gross"] / 100).mean() * 100)
        log(f"  {name:24s} 实测毛 {tes['gross']:+7.4f}%  "
            f"随机均值 {draws.mean() * 100:+7.4f}%  "
            f"随机≥实测概率 {pctl:5.1f}%")

    # ---------- 4. 滚动前推 ----------
    log("\n=== 4. 滚动前推（每年用此前数据选 F17 阈值）===")
    for y in sorted(p["date"].dt.year().unique().to_list()):
        tr = base.filter(pl.col("date").dt.year() < y)
        te = base.filter(pl.col("date").dt.year() == y)
        if tr.height < 500 or te.height < 50:
            continue
        best = None
        for q in (0.10, 0.20, 0.30, 0.40, 0.50):
            c = float(tr["F17"].quantile(q))
            s = stat(tr.filter(pl.col("F17") <= c)["g"].to_numpy())
            if s.get("n", 0) < 200:
                continue
            if best is None or s["gross"] > best[1]["gross"]:
                best = (c, s, q)
        if not best:
            continue
        c, _, q = best
        te_s = stat(te.filter(pl.col("F17") <= c)["g"].to_numpy())
        log(f"  {y}: 选 F17<={q:.0%}({c:.4f}) → 当年 {fmt(te_s)}")

    # ---------- 5. 可执行性 ----------
    log("\n=== 5. 可执行性（F17+turnover 组合）===")
    e = ((pl.col("F17") <= cut.get("F17", 0.15))
         & (pl.col("turnover_rate") <= cut.get("turnover_rate", 8.0)))
    sel = base.filter(e)
    per_day = sel.group_by("date").agg(pl.len().alias("n"))
    log(f"  信号 {sel.height} 笔 / {per_day.height} 个交易日，"
        f"日均 {per_day['n'].mean():.2f} 笔，最多 {per_day['n'].max()} 笔")
    log(f"  超 {C.DEFAULT.n_slots} 份的 {int((per_day['n'] > C.DEFAULT.n_slots).sum())} 天"
        f"（{(per_day['n'] > C.DEFAULT.n_slots).mean() * 100:.1f}%）")
    # 若每日只取 F17 最低的 5 只
    topk = (sel.sort("F17").group_by("date", maintain_order=True)
            .head(C.DEFAULT.n_slots))
    log(f"  每日取 F17 最低 {C.DEFAULT.n_slots} 只后：{fmt(stat(topk['g'].to_numpy()))}")
    te_topk = topk.filter(pl.col("date") >= pl.lit(SPLIT).str.to_date())
    log(f"    其中测试集：{fmt(stat(te_topk['g'].to_numpy()))}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
