"""逐笔失败分析：把亏损交易按原因拆开，找哪一类可以砍掉。

背景
----
`reversal_check.py` 确认 `首板 & gap_q<=0.10 & gap<0` 有真实毛收益
（全样本 +0.382%，t=4.31；测试集 +0.334%），但被 0.35% 成本吃掉。
本脚本不做新策略搜索，只做一件事：**把盈利笔和亏损笔的特征分开**，
判断亏损是「系统性可识别」还是「随机分布」。

这一点决定下一步：
    * 若能低成本识别亏损失败样本 → 加过滤，把 +0.38% 提到能覆盖成本
    * 若亏损随机分布 → 该方向已到天花板，应换方向

分节
----
1. 盈亏两组的特征均值对比（哪些特征区分度最高）
2. 单特征分桶的收益单调性（找可用阈值）
3. 组合过滤后的净收益与留存率
4. 亏损笔的时间/集中度分布（是否集中在特定年份或板块）
5. 信号后验：按「信号强度」排序取前 N% 的效果
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import config as C  # noqa: E402

PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
OUT = r"D:\TSP\打板\logs\failure_analysis.log"
COST = 0.0035


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def describe(a: np.ndarray) -> dict:
    a = a[np.isfinite(a)]
    if not a.size:
        return {"n": 0}
    return {"n": int(a.size), "mean%": round(float(a.mean() * 100), 4),
            "med%": round(float(np.median(a) * 100), 4),
            "win%": round(float((a > 0).mean() * 100), 2),
            "std%": round(float(a.std(ddof=1) * 100), 3) if a.size > 1 else 0.0}


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()
    p = pl.read_parquet(PANEL)
    # 剔除无法定价的真一字（open_1 = 涨停价且全天未开板）
    dead = p.filter(
        (pl.col("open_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
        & (pl.col("low_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
    ).select(["symbol", "date"])
    p = p.join(dead, on=["symbol", "date"], how="anti").filter(pl.col("open_1") > 0)
    p = p.with_columns(
        (pl.col("close_2") * pl.col("f_2") / (pl.col("open_1") * pl.col("f_1")) - 1)
        .alias("g"))
    p = p.drop_nulls(["g"])

    SIG = ((pl.col("consecutive_limit_ups") == 1)
           & (pl.col("gap_q") <= 0.10) & (pl.col("gap") < 0))
    sig = p.filter(SIG)
    log(f"样本 {p.height} 条；信号「首板 & gap_q<=0.10 & gap<0」{sig.height} 条")
    log(f"信号毛均值 {sig['g'].mean() * 100:+.4f}%  "
        f"净(成本 {COST * 100:.2f}%) {(sig['g'].mean() - COST) * 100:+.4f}%")

    g = sig["g"].to_numpy()
    win = g > 0
    log(f"\n盈利 {win.sum()} 笔（{win.mean() * 100:.2f}%），"
        f"亏损 {(~win).sum()} 笔（{(~win).mean() * 100:.2f}%）")
    log(f"盈利笔均值 {g[win].mean() * 100:+.2f}%，亏损笔均值 {g[~win].mean() * 100:+.2f}%")

    # ---------- 1. 盈亏两组的特征差异 ----------
    log("\n=== 1. 盈亏两组特征对比（找区分度）===")
    feats = [c for c in ("gap", "gap_q", "eps", "score", "score_pct", "F09",
                         "F10", "F11", "F13", "F15", "F16", "F17", "F18a",
                         "F18b", "F19", "F20", "F21", "F22", "F23",
                         "turnover_rate", "amount", "consecutive_limit_ups",
                         "float_shares", "raw_close")
             if c in sig.columns]
    rows = []
    for f in feats:
        v = sig[f].cast(pl.Float64)
        ok = v.is_not_null() & pl.Series(np.isfinite(g))
        a = v.to_numpy()[ok.to_numpy()]
        gg = g[ok.to_numpy()]
        if a.size < 100:
            continue
        m_win = np.nanmean(a[gg > 0])
        m_los = np.nanmean(a[gg <= 0])
        sd = np.nanstd(a)
        # 标准化差异（效应量），>0.1 才算有点区分度
        d = (m_win - m_los) / sd if sd else 0.0
        rows.append((abs(d), f, m_win, m_los, d))
    rows.sort(reverse=True)
    for _, f, mw, ml, d in rows[:15]:
        log(f"  {f:20s} 盈利组 {mw:+10.4f}  亏损组 {ml:+10.4f}  效应量 {d:+.4f}")

    # ---------- 2. 单特征分桶收益 ----------
    log("\n=== 2. 单特征分桶（每桶 ≥200 笔才算）===")
    for f in [r[1] for r in rows[:8]]:
        v = sig[f].cast(pl.Float64)
        if v.null_count() > sig.height * 0.5:
            continue
        qs = [0.1, 0.25, 0.5, 0.75, 0.9]
        cuts = [float(v.quantile(q)) for q in qs]
        log(f"  -- {f}（切点 {[round(c, 4) for c in cuts]}）")
        bounds = [-np.inf] + cuts + [np.inf]
        for lo, hi in zip(bounds, bounds[1:]):
            m = (v >= lo) & (v < hi)
            a = g[m.fill_null(False).to_numpy()]
            if a.size < 200:
                continue
            d = describe(a)
            log(f"     [{lo:9.4f},{hi:9.4f}) n={d['n']:5d} "
                f"毛={d['mean%']:+7.4f}% 净={(d['mean%'] - 0.35):+7.4f}% "
                f"胜率={d['win%']:5.2f}%")

    # ---------- 3. 组合过滤 ----------
    log("\n=== 3. 组合过滤（在信号内再叠加条件）===")
    base = sig["g"].mean()
    log(f"  基线（无额外过滤）n={sig.height} 毛 {base * 100:+.4f}% "
        f"净 {(base - COST) * 100:+.4f}%")
    combos = [
        ("gap 更深（gap_q<=0.05）", pl.col("gap_q") <= 0.05),
        ("gap 极弱（gap<-2%）", pl.col("gap") < -0.02),
        ("eps<=0", pl.col("eps") <= 0),
        ("eps<=-1%", pl.col("eps") <= -0.01),
        ("eps>-1%", pl.col("eps") > -0.01),
        ("小市值（F10 后 50%）", pl.col("F10") <= pl.col("F10").median()),
        ("低换手（F09 前 50%）", pl.col("F09") <= pl.col("F09").median()),
        ("score 后 50%", pl.col("score") <= pl.col("score").median()),
        ("成交额>5千万", pl.col("amount") > 5e7),
        ("股价<10元", pl.col("raw_close") < 10),
    ]
    for name, e in combos:
        t = sig.filter(e)
        if t.height < 200:
            log(f"  {name:24s} n={t.height} 样本不足")
            continue
        m = t["g"].mean()
        log(f"  {name:24s} n={t.height:5d} 毛 {m * 100:+.4f}% "
            f"净 {(m - COST) * 100:+.4f}% 留存 {t.height / sig.height:.1%}")

    # ---------- 4. 亏损集中度 ----------
    log("\n=== 4. 亏损集中度 ===")
    sig2 = sig.with_columns(pl.col("date").dt.year().alias("年"))
    log("  按年：")
    for y in sorted(sig2["年"].unique().to_list()):
        a = sig2.filter(pl.col("年") == y)["g"].to_numpy()
        d = describe(a)
        log(f"    {y}: n={d['n']:5d} 毛={d['mean%']:+7.4f}% "
            f"净={(d['mean%'] - 0.35):+7.4f}% 胜率={d['win%']:5.2f}%")
    # 最差 20 笔的日期分布
    worst = sig.sort("g").head(20)
    log("\n  最差 20 笔：")
    for r in worst.iter_rows(named=True):
        log(f"    {r['date']} {r['symbol']:10s} g={r['g'] * 100:+7.2f}% "
            f"gap={r['gap'] * 100:+6.2f}% eps={r['eps'] * 100:+6.2f}%")

    # ---------- 5. 按信号强度排序取前 N ----------
    log("\n=== 5. 按单一维度排序取前 N%（信号强度后验）===")
    for f, asc in (("gap", True), ("gap_q", True), ("eps", True),
                   ("score", False), ("F10", True), ("F09", True)):
        if f not in sig.columns:
            continue
        s = sig.sort(f, descending=not asc, nulls_last=True)
        for frac in (0.1, 0.2, 0.3, 0.5):
            n = int(sig.height * frac)
            a = s.head(n)["g"].to_numpy()
            log(f"  {f:6s} {'低' if asc else '高'}前 {frac:.0%}（n={n:5d}）"
                f" 毛 {a.mean() * 100:+.4f}% 净 {(a.mean() - COST) * 100:+.4f}%")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
