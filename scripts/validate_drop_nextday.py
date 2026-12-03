# -*- coding: utf-8 -*-
"""统计：昨日涨停 → 今日大跌的票，次日表现如何？

这是给「T+1 被动持仓」用的决策依据。
场景：今天买入的票（昨日涨停）当天大跌，今天无法卖出，明天开盘是第一个决策点。

用 1694 天日线全样本：
  筛选 T 日涨停、T+1 日下跌的票
  统计 T+2 日的开盘/收盘表现，按跌幅分组
"""
import os
import sys

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csv_zh import write_csv_zh

DATA = "D:/TSP/data"
DAYS = sorted(x.split("=")[1] for x in os.listdir(f"{DATA}/kline_daily_enriched")
              if x.startswith("date="))

CACHE = {}
def load(dt):
    if dt not in CACHE:
        CACHE[dt] = pl.read_parquet(
            f"{DATA}/kline_daily_enriched/date={dt}/part.parquet").select(
            ["symbol", "open", "high", "low", "close", "turnover_rate",
             "consecutive_limit_ups"])
        if len(CACHE) > 8:
            for kk in list(CACHE)[:3]:
                del CACHE[kk]
    return CACHE[dt]


rows = []
for i in range(len(DAYS) - 2):
    d0, d1, d2 = DAYS[i], DAYS[i + 1], DAYS[i + 2]
    a = load(d0)
    lu = a.filter((pl.col("consecutive_limit_ups") >= 1)
                  & ~pl.col("symbol").str.ends_with(".BJ"))
    if lu.height < 10:
        continue
    b = load(d1).select(["symbol", pl.col("open").alias("o1"),
                         pl.col("close").alias("c1"),
                         pl.col("low").alias("l1")])
    c = load(d2).select(["symbol", pl.col("open").alias("o2"),
                         pl.col("close").alias("c2"),
                         pl.col("high").alias("h2"),
                         pl.col("consecutive_limit_ups").alias("lu2")])
    m = lu.join(b, on="symbol", how="inner").join(c, on="symbol", how="inner")
    if m.height < 10:
        continue
    # T+1 收益（今日表现）：相对 T 日收盘
    m = m.with_columns([
        (pl.col("c1") / pl.col("close") - 1).mul(100).alias("r1"),
        (pl.col("o2") / pl.col("c1") - 1).mul(100).alias("r2_open"),
        (pl.col("c2") / pl.col("c1") - 1).mul(100).alias("r2_close"),
        (pl.col("h2") / pl.col("c1") - 1).mul(100).alias("r2_high"),
        (pl.col("lu2") >= 2).alias("is_lianban2"),
        pl.lit(d0).alias("d0"),
    ])
    rows.append(m.select(["d0", "symbol", "r1", "r2_open", "r2_close", "r2_high",
                          "is_lianban2", "consecutive_limit_ups"]))

f = pl.concat(rows)
print(f"样本: {f.height} 条  {f['d0'].n_unique()} 个交易日\n")

# 分组：T+1 日的跌幅
f = f.with_columns(
    pl.when(pl.col("r1") <= -9).then(pl.lit("A 跌停(≤-9%)"))
    .when(pl.col("r1") <= -5).then(pl.lit("B 大跌(-5~-9%)"))
    .when(pl.col("r1") <= -2).then(pl.lit("C 中跌(-2~-5%)"))
    .when(pl.col("r1") < 0).then(pl.lit("D 小跌(0~-2%)"))
    .when(pl.col("r1") < 5).then(pl.lit("E 小涨(0~5%)"))
    .otherwise(pl.lit("F 大涨(>5%)")).alias("grp"))

print("=" * 78)
print("昨日涨停 → 今日表现 → 次日（T+2）结果")
print("=" * 78)
out = f.group_by("grp").agg([
    pl.len().alias("样本数"),
    pl.col("r1").mean().round(2).alias("今日涨幅%"),
    pl.col("r2_open").mean().round(2).alias("次日开盘%"),
    pl.col("r2_close").mean().round(2).alias("次日收盘%"),
    (pl.col("r2_open") > 0).mean().round(3).alias("次日高开率"),
    (pl.col("r2_close") > 0).mean().round(3).alias("次日红盘率"),
    pl.col("is_lianban2").mean().round(3).alias("次日连板率"),
]).sort("grp")
print(out.write_csv(None))

# ---- 重点：今天你遇到的情形（昨日涨停，今日跌 5~9% 或更多）----
print("=" * 78)
print("重点：今日大跌后的次日表现（对应沈阳机床/云鼎科技情形）")
print("=" * 78)
for lo, hi, label in [(-100, -9, "跌停"), (-9, -7, "-7~-9%"),
                      (-7, -5, "-5~-7%"), (-5, -3, "-3~-5%")]:
    s = f.filter(pl.col("r1").is_between(lo, hi))
    if s.height < 30:
        continue
    r2o = s["r2_open"]
    r2c = s["r2_close"]
    print(f"\n{label}: {s.height} 条")
    print(f"  次日开盘: 均值 {r2o.mean():+.2f}%  中位 {r2o.median():+.2f}%  "
          f"5%分位 {r2o.quantile(0.05):+.2f}%")
    print(f"  次日收盘: 均值 {r2c.mean():+.2f}%  中位 {r2c.median():+.2f}%")
    print(f"  高开率 {(r2o>0).mean()*100:.1f}%  红盘率 {(r2c>0).mean()*100:.1f}%")
    print(f"  次日最低(开盘买) 5%分位: {s['r2_high'].quantile(0.05):+.2f}%")

# ---- 分连板数 ----
print("\n" + "=" * 78)
print("按 T 日连板数 × 今日大跌，次日开盘表现")
print("=" * 78)
sub = f.filter(pl.col("r1") < -5)
res = sub.group_by("consecutive_limit_ups").agg([
    pl.len().alias("样本数"),
    pl.col("r2_open").mean().round(2).alias("次日开盘%"),
    pl.col("r2_close").mean().round(2).alias("次日收盘%"),
    (pl.col("r2_open") > 0).mean().round(3).alias("高开率"),
]).filter(pl.col("样本数") >= 20).sort("consecutive_limit_ups")
print(res.write_csv(None))

# ---- 存盘 ----
out2 = f.group_by("grp").agg([
    pl.len().alias("样本数"),
    pl.col("r2_open").mean().round(2).alias("次日开盘%"),
    pl.col("r2_close").mean().round(2).alias("次日收盘%"),
    (pl.col("r2_open") > 0).mean().round(3).alias("次日高开率"),
    (pl.col("r2_close") > 0).mean().round(3).alias("次日红盘率"),
]).sort("grp")
write_csv_zh(out2, "D:/TSP/打板/reports/20261201_涨停次日大跌后表现.csv")
print("\n已保存 reports/20261201_涨停次日大跌后表现.csv")
