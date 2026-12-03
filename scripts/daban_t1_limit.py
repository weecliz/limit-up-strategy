"""真正可执行的「打板」口径：T+1 挂涨停价买单，被动成交。

为什么必须重算
--------------
前几个脚本都用了「10:00 已封」或「全天封死」这类**事后才知道**的条件，
算出来的 +1.3% / +4.1% 是选择偏差（能涨的恰好是买不到的那批）。

可执行的做法只有一个：T 日封板 → T+1 开盘时挂一个**涨停价买单**，
等人卖给你。能不能成交取决于价格有没有触及涨停价，以及触及那一刻
有没有卖盘：

    成交条件  high_1 >= limit_px_1            （当天触及过涨停价）
              且 (open_1 < limit_px_1          （不是一字开在涨停）
                  或 low_1 < limit_px_1)       （一字但中途被砸开）

    成交价     limit_px_1（挂单价）

    收益       E1  = open_2*f_2 / (limit_px_1*f_1) - 1
               E0p = close_2*f_2 / (limit_px_1*f_1) - 1

这是无前视的：T+1 开盘时只知道 T 日封板，挂单动作不依赖任何 T+1 盘中信息。

对照口径
--------
* 「T+1 开盘买」（E0，`daily_only_eval.py` 用的）—— 需要 T+1 竞价有量，
  一字板买不到。
* 本口径在**一字板**上反而能成交（因为一字板开盘有大量卖单在涨停价），
  这跟 E0 的可得性正好互补。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import config as C  # noqa: E402

PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
OUT = r"D:\TSP\打板\logs\daban_t1_limit.log"

EPS = C.LIMIT_EPS
COST = C.DEFAULT.commission * 2 + C.DEFAULT.stamp \
    + C.DEFAULT.buy_slip + C.DEFAULT.sell_slip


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


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()
    p = pl.read_parquet(PANEL)
    log(f"面板 {p.height} 笔 / {p['symbol'].n_unique()} 只 / "
        f"{p['date'].n_unique()} 天；成本 {COST * 100:.3f}%")

    base = p.filter(pl.col("is_sealed") & pl.col("limit_px_1").is_not_null()
                    & pl.col("open_2").is_not_null())
    log(f"封板且有 T+1/T+2 行情：{base.height} 笔")

    base = base.with_columns([
        (pl.col("high_1") >= pl.col("limit_px_1") - EPS).alias("touch"),
        ((pl.col("open_1") < pl.col("limit_px_1") - EPS)
         | (pl.col("low_1") < pl.col("limit_px_1") - EPS)).alias("has_seller"),
        (pl.col("open_2") * pl.col("f_2")
         / (pl.col("limit_px_1") * pl.col("f_1")) - 1).alias("r_e1"),
        (pl.col("close_2") * pl.col("f_2")
         / (pl.col("limit_px_1") * pl.col("f_1")) - 1).alias("r_e0p"),
    ]).with_columns(
        (pl.col("touch") & pl.col("has_seller")).alias("filled"))

    log(f"触及涨停 {base.filter(pl.col('touch')).height} 笔 / "
        f"其中一字需砸开 {base.filter(pl.col('touch') & ~pl.col('has_seller')).height} 笔"
        f"（买不到）")
    f = base.filter(pl.col("filled"))
    log(f"可成交 {f.height} 笔（{f.height / base.height * 100:.1f}%）")

    log("\n" + "=" * 80)
    log("【一】无条件下打板（T+1 挂涨停价）")
    log("=" * 80)
    log("  E1  " + one(f["r_e1"].to_numpy().astype(float)))
    log("  E0p " + one(f["r_e0p"].to_numpy().astype(float)))

    # 按 T 日封板强度拆分（这些在 T 日收盘即可知，无前视）
    log("\n" + "=" * 80)
    log("【二】按 T 日已知特征分层（T 日收盘可判定，无前视）")
    log("=" * 80)
    log("  连板数")
    for k in (1, 2, 3, 4):
        s = f.filter(pl.col("consecutive_limit_ups") == k)
        if s.height < 30:
            continue
        log(f"    {k} 板 n={s.height:5d} E1  "
            + one(s["r_e1"].to_numpy().astype(float)))
        log(f"    {k} 板        E0p "
            + one(s["r_e0p"].to_numpy().astype(float)))

    log("\n  是否一字（T 日）")
    for lab, q in (("一字", pl.col("strict_one_word")),
                   ("非一字", ~pl.col("strict_one_word"))):
        s = f.filter(q)
        if s.height < 30:
            continue
        log(f"    {lab:4s} n={s.height:5d} E1  "
            + one(s["r_e1"].to_numpy().astype(float)))
        log(f"    {lab:4s}      E0p "
            + one(s["r_e0p"].to_numpy().astype(float)))

    log("\n  T 日换手率五分位（日线可得）")
    q20 = f.select(pl.col("turnover_rate").quantile(0.2)).item()
    q40 = f.select(pl.col("turnover_rate").quantile(0.4)).item()
    q60 = f.select(pl.col("turnover_rate").quantile(0.6)).item()
    q80 = f.select(pl.col("turnover_rate").quantile(0.8)).item()
    b = [-np.inf, q20, q40, q60, q80, np.inf]
    for i, (lo, hi) in enumerate(zip(b, b[1:]), 1):
        s = f.filter((pl.col("turnover_rate") >= lo)
                     & (pl.col("turnover_rate") < hi))
        if s.height < 30:
            continue
        log(f"    Q{i} n={s.height:5d} E1  "
            + one(s["r_e1"].to_numpy().astype(float)))

    log("\n  T 日成交额五分位")
    a20 = f.select(pl.col("amount").quantile(0.2)).item()
    a40 = f.select(pl.col("amount").quantile(0.4)).item()
    a60 = f.select(pl.col("amount").quantile(0.6)).item()
    a80 = f.select(pl.col("amount").quantile(0.8)).item()
    b = [-np.inf, a20, a40, a60, a80, np.inf]
    for i, (lo, hi) in enumerate(zip(b, b[1:]), 1):
        s = f.filter((pl.col("amount") >= lo) & (pl.col("amount") < hi))
        if s.height < 30:
            continue
        log(f"    Q{i} n={s.height:5d} E1  "
            + one(s["r_e1"].to_numpy().astype(float)))

    # 按年（检验稳定性）
    log("\n" + "=" * 80)
    log("【三】按年")
    log("=" * 80)
    f = f.with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 4)
                       .alias("yr"))
    for y in sorted(f["yr"].unique().to_list()):
        s = f.filter(pl.col("yr") == y)
        log(f"  {y} n={s.height:5d} E1  "
            + one(s["r_e1"].to_numpy().astype(float)))

    # 逐日组合：每天最多买 N 只（按 T 日成交额或连板数排序）
    log("\n" + "=" * 80)
    log("【四】逐日组合（每天限 N 只，按 T 日成交额降序）")
    log("=" * 80)
    ranks = f.with_columns(
        pl.col("amount").rank("ordinal", descending=True)
        .over("date").alias("_rk"))
    for n in (1, 3, 5, 999):
        pick = ranks.filter(pl.col("_rk") <= n)
        daily = (pick.group_by("date")
                 .agg([pl.col("r_e1").mean().alias("e1"),
                       pl.col("r_e0p").mean().alias("e0p")])
                 .sort("date"))
        if daily.height < 30:
            continue
        log(f"  每日 {n if n < 999 else '全部'} 只：{pick.height} 笔 / "
            f"{daily.height} 天")
        for col, lab in (("e1", "E1"), ("e0p", "E0p")):
            v = daily[col].to_numpy().astype(float)
            v = v[np.isfinite(v)]
            if v.size < 30:
                continue
            log(f"    {lab:4s} 日均净{(v.mean() - COST) * 100:+7.3f}% "
                f"t{v.mean() / (v.std(ddof=1) / np.sqrt(v.size)):+6.2f} "
                f"胜率{(v > COST).mean() * 100:.1f}%")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
