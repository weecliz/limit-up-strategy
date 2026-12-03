"""对「首板 + 弱开盘」方向的严格检验：是否真实、是否可执行、成本是否可覆盖。

为什么需要这个脚本
----------------
`param_search.py` 发现 `首板 & gap_q<=0.10 & gap<0` 在训练/测试都是毛收益
正、净收益接近零。但存在三个必须排除的替代解释：

1. **选择偏差**：`gap_q<=0.10` 这个阈值是从全样本诊断里挑出来的，训练集
   结果并非真正样本外。用**滚动前推（walk-forward）**重测：每年只用此前
   数据选阈值，再在该年验证。
2. **成本假设过重**：v6.6 的成本模型是 买入滑点 0.10% + 卖出滑点 0.15% +
   佣金双边 0.05% + 印花税 0.05% = 0.35%。但**买入价就是竞价成交价
   `open_1`**，按定义没有买入滑点（你拿到的就是集合竞价出清价），这部分
   可能被重复计算。需要做成本敏感性，明确盈亏平衡点在哪。
3. **统计显著性**：+0.3% 的毛收益在 3000+ 笔上是否显著？算 t 值。

另外检验：
    * 日均笔数（同时持仓是否超过 5 份份额约束）
    * 逐年稳定性
    * 收益来自均值回复还是右尾
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import config as C  # noqa: E402

PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
OUT = r"D:\TSP\打板\logs\reversal_check.log"


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def tstat(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    if a.size < 2 or a.std(ddof=1) == 0:
        return float("nan")
    return float(a.mean() / (a.std(ddof=1) / np.sqrt(a.size)))


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()
    p = pl.read_parquet(PANEL)
    dead = p.filter(
        (pl.col("open_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
        & (pl.col("low_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
    ).select(["symbol", "date"])
    p = p.join(dead, on=["symbol", "date"], how="anti").filter(pl.col("open_1") > 0)
    # 毛收益（不加任何成本）
    p = p.with_columns(
        (pl.col("close_2") * pl.col("f_2") / (pl.col("open_1") * pl.col("f_1")) - 1)
        .alias("g"))
    log(f"可定价样本 {p.height} 条")

    SIG = ((pl.col("consecutive_limit_ups") == 1)
           & (pl.col("gap_q") <= 0.10) & (pl.col("gap") < 0))
    sig = p.filter(SIG)

    # ---------- 1. 全样本毛收益与显著性 ----------
    a_all = sig["g"].drop_nulls().to_numpy()
    log(f"\n=== 1. 全样本（2019–2026）信号「首板 & gap_q<=0.10 & gap<0」 ===")
    log(f"  笔数 {a_all.size}  毛均值 {a_all.mean() * 100:+.4f}%  "
        f"中位 {np.median(a_all) * 100:+.4f}%  胜率 {(a_all > 0).mean() * 100:.2f}%")
    log(f"  t 值 {tstat(a_all):.3f}（|t|>2 才谈显著）")
    log(f"  标准差 {a_all.std(ddof=1) * 100:.3f}%")

    # ---------- 2. 成本敏感性与盈亏平衡 ----------
    log("\n=== 2. 成本敏感性（毛均值 %.4f%%）===" % (a_all.mean() * 100))
    for name, c in (("v6.6 口径（含买入滑点 0.10%）", 0.0035),
                    ("去掉买入滑点（按竞价成交价成交）", 0.0025),
                    ("仅佣金+印花税（0.10%）", 0.0010),
                    ("仅印花税+佣金双边（0.075%）", 0.00075)):
        log(f"  {name:36s} 成本 {c * 100:.3f}% → 净 {a_all.mean() * 100 - c * 100:+.4f}%")
    be = a_all.mean()
    log(f"  **盈亏平衡成本 = {be * 100:.4f}%**（高于此则亏）")

    # ---------- 3. 滚动前推：每年只用此前数据选阈值 ----------
    log("\n=== 3. 滚动前推（walk-forward）：每年用此前全部数据选 gap_q 阈值 ===")
    years = sorted(p["date"].dt.year().unique().to_list())
    for y in years:
        hist = p.filter(pl.col("date").dt.year() < y)
        cur = p.filter(pl.col("date").dt.year() == y)
        if not hist.height or not cur.height:
            continue
        # 只用历史数据选：在历史集上试阈值，取毛收益最高的
        best_q, best_v = None, -9e9
        for q in (0.05, 0.10, 0.15, 0.20, 0.30):
            e = ((pl.col("consecutive_limit_ups") == 1)
                 & (pl.col("gap_q") <= q) & (pl.col("gap") < 0))
            v = hist.filter(e)["g"].drop_nulls().mean()
            if v is not None and v > best_v:
                best_q, best_v = q, v
        e = ((pl.col("consecutive_limit_ups") == 1)
             & (pl.col("gap_q") <= best_q) & (pl.col("gap") < 0))
        cur_s = cur.filter(e)["g"].drop_nulls()
        v = cur_s.mean() if cur_s.len() else float("nan")
        log(f"  {y}: 历史选中阈值 gap_q<={best_q:.2f}（历史毛 {best_v * 100:+.3f}%）"
            f" → 当年 {cur_s.len():5d} 笔 毛 {v * 100:+.4f}%  t={tstat(cur_s.to_numpy()):.2f}")

    # ---------- 4. 逐年稳定性 ----------
    log("\n=== 4. 逐年（固定 gap_q<=0.10 口径）===")
    for y in years:
        a = p.filter(SIG & (pl.col("date").dt.year() == y))["g"].drop_nulls().to_numpy()
        if not a.size:
            continue
        log(f"  {y}: {a.size:5d} 笔  毛 {a.mean() * 100:+.4f}%  "
            f"净(v6.6成本) {(a.mean() - 0.0035) * 100:+.4f}%  "
            f"胜率 {(a > 0).mean() * 100:5.2f}%  t={tstat(a):.2f}")

    # ---------- 5. 可执行性：日均笔数 / 份额约束 ----------
    log("\n=== 5. 可执行性 ===")
    per_day = sig.group_by("date").agg(pl.len().alias("n"))
    log(f"  信号日数 {per_day.height}，日均笔数 {per_day['n'].mean():.2f}，"
        f"最多 {per_day['n'].max()} 笔/日，超过 5 份的日数 "
        f"{(per_day['n'] > C.DEFAULT.n_slots).sum()} 天"
        f"（{(per_day['n'] > C.DEFAULT.n_slots).mean() * 100:.1f}%）")

    # ---------- 6. 收益结构：均值回复还是右尾 ----------
    log("\n=== 6. 收益结构 ===")
    for q in (1, 5, 25, 50, 75, 95, 99):
        log(f"  P{q:<2d} = {np.percentile(a_all, q) * 100:+7.3f}%")
    log(f"  最大 {a_all.max() * 100:+.2f}%  最小 {a_all.min() * 100:+.2f}%")
    # 剔除右尾 1% 后
    cut = np.percentile(a_all, 99)
    trimmed = a_all[a_all <= cut]
    log(f"  剔除右尾 1%（>{cut * 100:+.2f}%）后 {trimmed.size} 笔 毛 {trimmed.mean() * 100:+.4f}%")

    # ---------- 7. 对照：同池其他方向 ----------
    log("\n=== 7. 对照（同口径，固定阈值）===")
    for name, e in (
        ("首板 & gap_q<=0.10 & gap<0（本方向）", SIG),
        ("首板 & gap_q<=0.10（不限 gap 正负）",
         (pl.col("consecutive_limit_ups") == 1) & (pl.col("gap_q") <= 0.10)),
        ("首板 & gap_q<=0.10 & gap>=0（强势开盘）",
         (pl.col("consecutive_limit_ups") == 1) & (pl.col("gap_q") <= 0.10)
         & (pl.col("gap") >= 0)),
        ("全池（基线）", pl.lit(True)),
    ):
        a = p.filter(e)["g"].drop_nulls().to_numpy()
        log(f"  {name:38s} {a.size:6d} 笔  毛 {a.mean() * 100:+.4f}%  t={tstat(a):6.2f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
