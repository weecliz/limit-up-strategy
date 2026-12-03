"""把「10:00 已涨停」的票按 5 分钟数据分成「10:00 后能买到 / 买不到」。

问题链
------
1. `pre1000_buy1000.py`：10:00 已涨停的 756 笔按涨停价算 T+2 净 +1.30%
   （t=+7.75）—— 但这是「假如买得到」。
2. 日线 `low_1 < limit_px` 显示这 756 笔全都曾在盘中开板，但日线不区分
   开板发生在 10:00 之前还是之后。若 10:00 前的开板，10:00 挂单仍买不到。
3. 本脚本用 5 分钟的 `lo_after`（10:00 之后的最低价）判定：
       lo_after < limit_px - eps  → 10:00 后打开过 → 挂涨停价能成交
       lo_after >= limit_px - eps → 10:00 后一直封死 → 买不到，样本应剔除

这一步决定了「10:00 追涨停」这条分支到底有没有容量。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
PRE = r"D:\TSP\data_bs\pre1000.csv"
POST = r"D:\TSP\data_bs\post1000.csv"
OUT = r"D:\TSP\打板\logs\pre1000_fill.log"

COST = 0.0035
EPS = 0.001


def log(msg: str = "") -> None:
    print(msg, flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def one(x: np.ndarray, cost: float = COST) -> str:
    x = x[np.isfinite(x)]
    if x.size < 5:
        return f"n={x.size} 不足"
    sd = x.std(ddof=1)
    t = x.mean() / (sd / np.sqrt(x.size)) if sd > 0 else 0.0
    return (f"毛{x.mean() * 100:+7.3f}% 净{(x.mean() - cost) * 100:+7.3f}% "
            f"t{t:+6.2f} 胜{(x > cost).mean() * 100:5.1f}% n={x.size}")


def build() -> pl.DataFrame:
    p = pl.read_parquet(PANEL)
    p = p.with_columns(
        pl.col("date_1").cast(pl.Utf8).str.slice(0, 10).alias("buy_date"))
    pre = (pl.read_csv(PRE)
           .with_columns(pl.col("date").cast(pl.Utf8).alias("buy_date"))
           .drop("date"))
    post = (pl.read_csv(POST)
            .with_columns(pl.col("date").cast(pl.Utf8).alias("buy_date"))
            .drop("date"))
    j = (p.join(pre, on=["symbol", "buy_date"], how="inner")
         .join(post, on=["symbol", "buy_date"], how="left"))

    j = j.with_columns(
        (pl.col("open_1") * (1 + pl.col("f_pre1000_ret"))).alias("px1000"))
    return j.with_columns([
        # 10:00 是否已在涨停价
        (pl.col("px1000") >= pl.col("limit_px_1") - EPS)
        .alias("locked_1000"),
        # 10:00 之后是否打开过涨停（只有 10:00 已封的样本才需要）
        (pl.col("lo_after") < pl.col("limit_px_1") - EPS)
        .alias("opened_after"),
        (pl.col("open_2") * pl.col("f_2")
         / (pl.col("open_1") * pl.col("f_1")) - 1).alias("r_open_e1"),
        (pl.col("close_2") * pl.col("f_2")
         / (pl.col("open_1") * pl.col("f_1")) - 1).alias("r_open_e0p"),
        (pl.col("open_2") * pl.col("f_2")
         / (pl.col("px1000") * pl.col("f_1")) - 1).alias("r_1000_e1"),
        (pl.col("close_2") * pl.col("f_2")
         / (pl.col("px1000") * pl.col("f_1")) - 1).alias("r_1000_e0p"),
        (pl.col("open_2") * pl.col("f_2")
         / (pl.col("limit_px_1") * pl.col("f_1")) - 1).alias("r_lock_e1"),
        (pl.col("close_2") * pl.col("f_2")
         / (pl.col("limit_px_1") * pl.col("f_1")) - 1).alias("r_lock_e0p"),
    ])


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()
    j = build()
    log(f"面板 ∩ pre ∩ post：{j.height} 笔 / {j['symbol'].n_unique()} 只 / "
        f"{j['buy_date'].n_unique()} 日")
    miss_post = j.filter(pl.col("lo_after").is_null()).height
    log(f"缺 5 分钟数据（post 未覆盖）：{miss_post} 笔")

    tradable = j.filter(
        pl.col("is_sealed") & pl.col("lo_after").is_not_null()
        & ~((pl.col("open_1") >= pl.col("limit_px_1") - EPS)
            & (pl.col("low_1") >= pl.col("limit_px_1") - EPS)))
    log(f"可交易封板样本：{tradable.height} 笔")

    free = tradable.filter(~pl.col("locked_1000"))
    lock = tradable.filter(pl.col("locked_1000"))
    log(f"\n【拆分】10:00 未涨停 {free.height} 笔 / "
        f"10:00 已涨停 {lock.height} 笔")

    log("\n" + "=" * 80)
    log("【一】10:00 未涨停 → 按 10:00 价买入（可直接成交）")
    log("=" * 80)
    log("  E1  " + one(free["r_1000_e1"].to_numpy().astype(float)))
    log("  E0p " + one(free["r_1000_e0p"].to_numpy().astype(float)))
    log("  （对照：同样这批票 T+1 开盘买入）")
    log("  开盘E1  " + one(free["r_open_e1"].to_numpy().astype(float)))
    log("  开盘E0p " + one(free["r_open_e0p"].to_numpy().astype(float)))

    log("\n" + "=" * 80)
    log("【二】10:00 已涨停 → 按涨停价买入，区分能否成交")
    log("=" * 80)
    of = lock.filter(pl.col("opened_after").fill_null(False))
    nf = lock.filter(~pl.col("opened_after").fill_null(False))
    log(f"  10:00 之后开板过（能买到）：{of.height} 笔")
    log("    涨停价买入 E1  "
        + one(of["r_lock_e1"].to_numpy().astype(float)))
    log("    涨停价买入 E0p "
        + one(of["r_lock_e0p"].to_numpy().astype(float)))
    log(f"  10:00 之后一直封死（买不到，应剔除）：{nf.height} 笔")
    if nf.height > 0:
        log("    参考（不可成交）E1 "
            + one(nf["r_lock_e1"].to_numpy().astype(float)))
        log("    参考（不可成交）E0p "
            + one(nf["r_lock_e0p"].to_numpy().astype(float)))

    log("\n" + "=" * 80)
    log("【三】合并后的真实可交易集（10:00 未涨停 + 10:00 封板但后开板）")
    log("=" * 80)
    real = pl.concat([
        free.select(["symbol", "buy_date", "consecutive_limit_ups", "gap",
                     "r_1000_e1", "r_1000_e0p", "f_pre1000_ret"])
        .with_columns(pl.lit("10:00未封").alias("grp")),
        of.select(["symbol", "buy_date", "consecutive_limit_ups", "gap",
                   "r_lock_e1", "r_lock_e0p", "f_pre1000_ret"])
        .rename({"r_lock_e1": "r_1000_e1", "r_lock_e0p": "r_1000_e0p"})
        .with_columns(pl.lit("10:00封后开").alias("grp")),
    ], how="diagonal_relaxed")
    log(f"  合计 {real.height} 笔（占封板可交易 "
        f"{real.height / tradable.height * 100:.1f}%）")
    for g in ("10:00未封", "10:00封后开"):
        s = real.filter(pl.col("grp") == g)
        log(f"  {g:10s} E1  "
            + one(s["r_1000_e1"].to_numpy().astype(float)))
        log(f"  {g:10s} E0p "
            + one(s["r_1000_e0p"].to_numpy().astype(float)))
    log("  合并  E1  " + one(real["r_1000_e1"].to_numpy().astype(float)))
    log("  合并  E0p " + one(real["r_1000_e0p"].to_numpy().astype(float)))

    # 10:00 前涨幅作为选股信号的增量价值（在真实可交易集内）
    log("\n" + "=" * 80)
    log("【四】真实可交易集内：10:00 前涨幅分档")
    log("=" * 80)
    x = real["f_pre1000_ret"].to_numpy().astype(float)
    ok = np.isfinite(x)
    cuts = [float(np.percentile(x[ok], q)) for q in (20, 40, 60, 80)]
    b = [-np.inf] + cuts + [np.inf]
    for i, (lo, hi) in enumerate(zip(b, b[1:]), 1):
        s = real.filter((pl.col("f_pre1000_ret") >= lo)
                        & (pl.col("f_pre1000_ret") < hi))
        log(f"  Q{i} [{lo:+.4f},{hi:+.4f}) E1  "
            + one(s["r_1000_e1"].to_numpy().astype(float)))
        log(f"  Q{i} [{lo:+.4f},{hi:+.4f}) E0p "
            + one(s["r_1000_e0p"].to_numpy().astype(float)))

    # 逐日组合
    log("\n" + "=" * 80)
    log("【五】逐日组合（真实可交易集，取 10:00 前涨幅最高 N%）")
    log("=" * 80)
    d = real.with_columns(
        (pl.col("f_pre1000_ret").rank("ordinal", descending=True)
         .over("buy_date") / pl.len().over("buy_date")).alias("_rk"))
    for top in (0.05, 0.1, 0.2, 1.0):
        pick = d.filter(pl.col("_rk") <= top)
        daily = (pick.group_by("buy_date")
                 .agg([pl.col("r_1000_e1").mean().alias("e1"),
                       pl.col("r_1000_e0p").mean().alias("e0p")])
                 .sort("buy_date"))
        if daily.height < 20:
            continue
        log(f"  前 {top:.0%}：{pick.height} 笔 / {daily.height} 天")
        for col, lab in (("e1", "E1"), ("e0p", "E0p")):
            v = daily[col].to_numpy().astype(float)
            v = v[np.isfinite(v)]
            if v.size < 20:
                continue
            log(f"    {lab:4s} 日均净{(v.mean() - COST) * 100:+7.3f}% "
                f"t{v.mean() / (v.std(ddof=1) / np.sqrt(v.size)):+6.2f} "
                f"胜率{(v > COST).mean() * 100:5.1f}%")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
