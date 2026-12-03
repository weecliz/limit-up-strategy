# -*- coding: utf-8 -*-
"""验证 12-01 评分在 12-02 盘中的表现。

注意：12-02 本地分区是盘中快照（10:45），不是收盘终态。
本脚本输出的是「盘中表现」，收盘后需重跑。
"""
import os
import sys

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csv_zh import write_csv_zh

DATA = "D:/TSP/data"
SCORE = "D:/TSP/打板/track/scores/20261201.csv"

sc = pl.read_csv(SCORE)
from csv_zh import COLUMN_ZH
rev = {}
for k, v in COLUMN_ZH.items():
    rev.setdefault(v, k)
rev["代码"] = "symbol"
sc = sc.rename({c: rev.get(c, c) for c in sc.columns})
print(f"12-01 评分池: {sc.height} 只")

t1 = pl.read_parquet(f"{DATA}/kline_daily_enriched/date=2026-12-01/part.parquet").select(
    ["symbol", pl.col("close").alias("buy_price")])
t2 = pl.read_parquet(f"{DATA}/kline_daily_enriched/date=2026-12-02/part.parquet").select(
    ["symbol", pl.col("open").alias("n_open"), pl.col("close").alias("n_close"),
     pl.col("high").alias("n_high"), pl.col("low").alias("n_low")])

m = sc.join(t1, on="symbol", how="inner").join(t2, on="symbol", how="inner")
print(f"配对样本: {m.height} 只\n")

m = m.with_columns([
    (pl.col("n_open") / pl.col("buy_price") - 1).mul(100).alias("r_open"),
    (pl.col("n_close") / pl.col("buy_price") - 1).mul(100).alias("r_now"),
    (pl.col("n_high") / pl.col("buy_price") - 1).mul(100).alias("r_high"),
    (pl.col("n_low") / pl.col("buy_price") - 1).mul(100).alias("r_low"),
])
n = m.height
m = m.with_columns((pl.col("score").rank(descending=True) / n).alias("pct"))

# 五分位
print("=" * 76)
print("按 12-01 评分分五档，12-02 盘中表现")
print("=" * 76)
m5 = m.with_columns(
    pl.when(pl.col("pct") <= 0.2).then(pl.lit("Q1 最高分"))
    .when(pl.col("pct") <= 0.4).then(pl.lit("Q2"))
    .when(pl.col("pct") <= 0.6).then(pl.lit("Q3"))
    .when(pl.col("pct") <= 0.8).then(pl.lit("Q4"))
    .otherwise(pl.lit("Q5 最低分")).alias("档位"))
res = m5.group_by("档位").agg([
    pl.len().alias("n"),
    pl.col("r_open").mean().round(2).alias("今日开盘%"),
    pl.col("r_now").mean().round(2).alias("现价收益%"),
    (pl.col("r_now") > 0).mean().round(3).alias("红盘率"),
]).sort("档位")
print(res.write_csv(None))

# 头尾对比
top = m.filter(pl.col("pct") <= 0.2)
bot = m.filter(pl.col("pct") > 0.8)
print(f"\nTOP20% (n={top.height}): 开盘 {top['r_open'].mean():+.2f}%  现价 {top['r_now'].mean():+.2f}%  红盘 {(top['r_now']>0).mean()*100:.0f}%")
print(f"BOT20% (n={bot.height}): 开盘 {bot['r_open'].mean():+.2f}%  现价 {bot['r_now'].mean():+.2f}%  红盘 {(bot['r_now']>0).mean()*100:.0f}%")
print(f"差距: 开盘 {top['r_open'].mean()-bot['r_open'].mean():+.2f}pp  现价 {top['r_now'].mean()-bot['r_now'].mean():+.2f}pp")

# 秩相关
def sp(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return np.corrcoef(rx, ry)[0, 1]

rho_o = sp(m["score"].to_numpy(), m["r_open"].to_numpy())
rho_n = sp(m["score"].to_numpy(), m["r_now"].to_numpy())
print(f"\n秩相关: 评分 vs 今日开盘 rho={rho_o:+.3f}   vs 现价 rho={rho_n:+.3f}")

# TOP20 明细
print("\n" + "=" * 76)
print("TOP20% 明细")
print("=" * 76)
cols = ["symbol", "name", "score", "consecutive_limit_ups", "turnover_rate",
        "buy_price", "n_open", "n_close", "r_open", "r_now"]
print(m.filter(pl.col("pct") <= 0.2).sort("score", descending=True)
      .select([c for c in cols if c in m.columns]).head(25).write_csv(None))

# BOT20 明细
print("\n" + "=" * 76)
print("BOT20% 明细（对照）")
print("=" * 76)
print(m.filter(pl.col("pct") > 0.8).sort("score")
      .select([c for c in cols if c in m.columns]).head(15).write_csv(None))

m.write_csv("D:/TSP/打板/reports/20261202_评分验证_盘中.csv")
write_csv_zh(res, "D:/TSP/打板/reports/20261202_评分分档_盘中.csv")
print("\n已保存（盘中口径，收盘后需重跑）")
