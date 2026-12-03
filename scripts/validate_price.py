# -*- coding: utf-8 -*-
"""检验「股价」是否影响次日表现（低价股效应）。

动机：用户只参与 40 元以下的票。需确认这是「纯粹的风险偏好」还是
      「股价本身有预测力」——若是后者，应作为评分因子。

用 1694 天全量日线样本，补充 close 价格后检验。
"""
import os

import numpy as np
import polars as pl

DATA = "D:/TSP/data"
days = sorted(x.split("=")[1] for x in os.listdir(f"{DATA}/kline_daily_enriched")
              if x.startswith("date="))
regime = pl.read_parquet(f"{DATA}/regime_history/part.parquet").select(["date"])
regime = set(regime["date"].cast(pl.Utf8).str.slice(0, 10).to_list())
use = [d for d in days if d in regime]

CACHE = {}
def load(dt):
    if dt not in CACHE:
        CACHE[dt] = pl.read_parquet(
            f"{DATA}/kline_daily_enriched/date={dt}/part.parquet").select(
            ["symbol", "open", "close", "high", "low", "turnover_rate",
             "consecutive_limit_ups"])
        if len(CACHE) > 12:
            for k in list(CACHE)[:4]:
                del CACHE[k]
    return CACHE[dt]


def sp(x, y):
    if len(x) < 5:
        return np.nan
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return np.corrcoef(rx, ry)[0, 1]


recs = []
for i in range(1, len(use) - 1):
    today, nxt = use[i], use[i + 1]
    d = load(today)
    dn = load(nxt).select(["symbol", pl.col("open").alias("n_open")])
    d = d.join(dn, on="symbol", how="left")
    lu = d.filter((pl.col("consecutive_limit_ups") >= 1)
                  & pl.col("n_open").is_not_null()
                  & ~pl.col("symbol").str.ends_with(".BJ")
                  & (pl.col("close") > 0))
    if lu.height < 15:
        continue
    lu = lu.with_columns([
        (pl.col("n_open") / pl.col("close") - 1).mul(100).alias("r_next_open"),
        pl.lit(today).alias("d1"),
    ])
    recs.append(lu.select(["d1", "symbol", "close", "turnover_rate", "r_next_open"]))

f = pl.concat(recs)
print(f"样本: {f.height} 条  {f['d1'].n_unique()} 个交易日")

# 逐日截面：股价 vs 次日收益
rs = []
for dt, g in f.group_by("d1", maintain_order=True):
    if g.height < 15:
        continue
    rs.append(sp(g["close"].to_numpy(), g["r_next_open"].to_numpy()))
rs = np.array([r for r in rs if not np.isnan(r)])
print(f"\n=== 股价因子 ===")
print(f"rho 均值 = {rs.mean():+.3f}   正天占比 = {(rs>0).mean()*100:.1f}%   天数 = {len(rs)}")
print("（负 = 低价股次日表现更好；接近 0 = 无关）")

# 价格分组
print(f"\n=== 股价分组实际收益 ===")
out = []
for dt, g in f.group_by("d1", maintain_order=True):
    if g.height < 15:
        continue
    out.append(g.with_columns((pl.col("close").rank() / g.height).alias("pq")))
d = pl.concat(out)
d = d.with_columns(
    pl.when(pl.col("pq") <= 0.2).then(pl.lit("Q1最低价"))
    .when(pl.col("pq") <= 0.4).then(pl.lit("Q2"))
    .when(pl.col("pq") <= 0.6).then(pl.lit("Q3"))
    .when(pl.col("pq") <= 0.8).then(pl.lit("Q4"))
    .otherwise(pl.lit("Q5最高价")).alias("grp"))
print(d.group_by("grp").agg([
    pl.len().alias("n"),
    pl.col("close").median().round(1).alias("价格中位"),
    pl.col("r_next_open").mean().round(2).alias("次日开盘"),
    (pl.col("r_next_open") > 0).mean().round(3).alias("高开率"),
]).sort("grp").write_csv(None))

# 绝对价格分组（更贴合用户 40 元约束）
print("=== 按绝对价格分组 ===")
d2 = f.with_columns(
    pl.when(pl.col("close") < 10).then(pl.lit("<10元"))
    .when(pl.col("close") < 20).then(pl.lit("10-20元"))
    .when(pl.col("close") < 40).then(pl.lit("20-40元"))
    .when(pl.col("close") < 100).then(pl.lit("40-100元"))
    .otherwise(pl.lit(">100元")).alias("pg"))
print(d2.group_by("pg").agg([
    pl.len().alias("n"),
    pl.col("r_next_open").mean().round(2).alias("次日开盘"),
    (pl.col("r_next_open") > 0).mean().round(3).alias("高开率"),
]).sort("次日开盘", descending=True).write_csv(None))

# 控制换手后，价格是否仍有增量
print("=== 控制换手率后，价格因子的增量 ===")
out2 = []
for dt, g in f.group_by("d1", maintain_order=True):
    if g.height < 15:
        continue
    out2.append(g.with_columns([
        (pl.col("turnover_rate").rank() / g.height).alias("tq"),
        (pl.col("close").rank() / g.height).alias("pq"),
    ]))
d3 = pl.concat(out2)
for lo, hi, lab in [(0, 0.33, "低换手"), (0.33, 0.67, "中换手"), (0.67, 1.01, "高换手")]:
    s = d3.filter(pl.col("tq").is_between(lo, hi))
    if s.height < 100:
        continue
    r = []
    for dt, g in s.group_by("d1", maintain_order=True):
        if g.height < 5:
            continue
        r.append(sp(g["close"].to_numpy(), g["r_next_open"].to_numpy()))
    r = np.array([x for x in r if not np.isnan(x)])
    print(f"  {lab}: 价格rho={r.mean():+.3f}  天数={len(r)}")
