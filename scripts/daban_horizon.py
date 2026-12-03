"""可执行打板口径下，持有期延长到 T+10 能不能救回来？

`daban_t1_limit.py` 已判定：T+1 挂涨停价成交、T+2 开盘卖，毛 −1.661%。
但那只是「持 1 天」。设计文档的 `MAX_HOLD=10` 意味着状态机本来就可能拿
到 10 天。若负收益只是「次日情绪回吐」，拉到 T+5/T+10 或许能翻正。

口径（与 `daban_t1_limit.py` 完全一致的无前视成交集）
    T 日封板 → T+1 挂涨停价 → 成交价 = limit_px_1
    出场 = T+k 收盘价（k=2..10），复权口径 open/close * f
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import config as C  # noqa: E402
from limitup import data_loader as dl  # noqa: E402

PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
OUT = r"D:\TSP\打板\logs\daban_horizon.log"

EPS = C.LIMIT_EPS
COST = C.DEFAULT.commission * 2 + C.DEFAULT.stamp \
    + C.DEFAULT.buy_slip + C.DEFAULT.sell_slip
KS = (2, 3, 5, 7, 10)


def log(msg: str = "") -> None:
    print(msg, flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def one(x: np.ndarray) -> str:
    x = x[np.isfinite(x)]
    if x.size < 30:
        return f"n={x.size} 不足"
    sd = x.std(ddof=1)
    t = x.mean() / (sd / np.sqrt(x.size)) if sd > 0 else 0.0
    return (f"毛{x.mean() * 100:+7.3f}% 净{(x.mean() - COST) * 100:+7.3f}% "
            f"t{t:+6.2f} 胜{(x > COST).mean() * 100:5.1f}% n={x.size}")


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()

    p = pl.read_parquet(PANEL)
    base = p.filter(pl.col("is_sealed") & pl.col("limit_px_1").is_not_null())
    f = base.filter(
        (pl.col("high_1") >= pl.col("limit_px_1") - EPS)
        & ((pl.col("open_1") < pl.col("limit_px_1") - EPS)
            | (pl.col("low_1") < pl.col("limit_px_1") - EPS)))
    log(f"可成交打板样本 {f.height} 笔；成本 {COST * 100:.3f}%")

    # 用完整日线面板取 T+k 收盘（按 symbol 排序后的第 k 行，可能跨停牌）
    d = dl.load_daily(None).select(
        ["symbol", "date", "close", "f"]).sort(["symbol", "date"])
    # 注意：`dl.load_daily` 的 `close` 已经是复权价（= raw_close * f），
    # 再乘 f 就是双重复权（曾导致 T+2 收益算成 −7.3%）。
    d = d.with_columns(pl.col("close").alias("cf"))
    keys = f.select(["symbol", pl.col("date").alias("signal_date")])

    for k in KS:
        # 按交易日索引前移 k 行（不做跨 symbol 泄漏）
        shifted = (d.with_columns(
            pl.int_range(pl.len()).over("symbol").alias("_i"))
            .select(["symbol", "_i", "cf"]))
        idx = (d.with_columns(pl.int_range(pl.len()).over("symbol")
                              .alias("_i"))
               .select(["symbol", "date", "_i"]))
        key_i = keys.join(idx, left_on=["symbol", "signal_date"],
                          right_on=["symbol", "date"], how="inner")
        key_i = key_i.with_columns((pl.col("_i") + k).alias("_ik"))
        tgt = shifted.rename({"_i": "_ik", "cf": f"cf{k}"})
        j = key_i.join(tgt, on=["symbol", "_ik"], how="inner")

        t = f.join(j.select(["symbol", "signal_date", f"cf{k}"]),
                   left_on=["symbol", "date"],
                   right_on=["symbol", "signal_date"], how="inner")
        t = t.with_columns(
            (pl.col(f"cf{k}") / (pl.col("limit_px_1") * pl.col("f_1")) - 1)
            .alias("r"))
        log(f"\nT+{k} 收盘卖（可配对 {t.height} 笔）")
        log("  全部     " + one(t["r"].to_numpy().astype(float)))
        for kk in (1, 2):
            s = t.filter(pl.col("consecutive_limit_ups") == kk)
            if s.height >= 100:
                log(f"  {kk} 板     "
                    + one(s["r"].to_numpy().astype(float)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
