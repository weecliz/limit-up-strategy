# -*- coding: utf-8 -*-
"""验证「竞价量能占比」对一字板/涨停股的预测力。

指标定义：
  auction_ratio = 次日竞价成交量 / 当日全天成交量

直觉假设（用户提出）：
  一字板筹码锁死，平时没量；一旦竞价放巨量，说明有资金在出货。

用 11 天全市场分钟数据验证：
  取当日涨停股 → 计算次日首分钟成交量占当日全天量的比例 →
  看这个比例与【次日最终收益】的关系。

注意：首分钟(09:31)不完全等于竞价，但含竞价成交，是最接近的代理。
      真实竞价量需在 09:25 用实时接口取。
"""
import os

import numpy as np
import polars as pl

DATA = "D:/TSP/data"
MIN = f"{DATA}/kline_minute"
DAY = f"{DATA}/kline_daily_enriched"

days = sorted(x.split("=")[1] for x in os.listdir(MIN) if x.startswith("date="))
d_days = set(x.split("=")[1] for x in os.listdir(DAY) if x.startswith("date="))
# 只保留全市场覆盖的日期
full = []
for d in days:
    try:
        if pl.read_parquet(f"{MIN}/date={d}/part.parquet", columns=["symbol"])["symbol"].n_unique() >= 3000:
            full.append(d)
    except Exception:
        pass
print(f"全市场分钟覆盖: {len(full)} 天 {full[0]} ~ {full[-1]}")

CACHE = {}
def load(kind, dt, cols=None):
    key = (kind, dt, tuple(cols) if cols else None)
    if key not in CACHE:
        p = f"{DAY}/date={dt}/part.parquet" if kind == "day" else f"{MIN}/date={dt}/part.parquet"
        CACHE[key] = pl.read_parquet(p, columns=cols)
        if len(CACHE) > 10:
            for k in list(CACHE)[:3]:
                del CACHE[k]
    return CACHE[key]


def sp(x, y):
    if len(x) < 5:
        return np.nan
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return np.corrcoef(rx, ry)[0, 1]


rows = []
for i in range(len(full) - 1):
    today, nxt = full[i], full[i + 1]
    d = load("day", today, ["symbol", "close", "high", "low", "open",
                            "amount", "turnover_rate", "consecutive_limit_ups"])
    dn = load("day", nxt, ["symbol", "open", "close", "high", "low"])
    if d.height < 100 or dn.height < 100:
        continue
    lu = d.filter((pl.col("consecutive_limit_ups") >= 1)
                  & ~pl.col("symbol").str.ends_with(".BJ"))
    if lu.height < 15:
        continue
    lu_syms = lu["symbol"].to_list()

    # 次日首分钟量（含竞价成交）
    m_n = load("min", nxt)
    m_n = m_n.filter(pl.col("symbol").is_in(lu_syms))
    m_n = m_n.filter((pl.col("datetime").dt.hour().cast(pl.Int32) * 60
                      + pl.col("datetime").dt.minute().cast(pl.Int32)) == 571)
    first_min = m_n.select(["symbol", pl.col("volume").alias("fvol")])

    # 今日全天量（用日线 volume 更稳）
    dd = load("day", today, ["symbol", "volume", "amount"])
    dd = dd.select(["symbol", pl.col("volume").alias("dvol")])

    x = lu.join(first_min, on="symbol", how="inner").join(dd, on="symbol", how="left")
    x = x.join(dn.select(["symbol", pl.col("open").alias("n_open"),
                          pl.col("close").alias("n_close")]), on="symbol", how="inner")
    if x.height < 15:
        continue
    x = x.with_columns([
        (pl.col("fvol") / pl.col("dvol").clip(1)).alias("auc_ratio"),
        (pl.col("n_open") / pl.col("close") - 1).mul(100).alias("r_open"),
        (pl.col("n_close") / pl.col("close") - 1).mul(100).alias("r_close"),
        ((pl.col("high") - pl.col("low")) / pl.col("low") * 100).alias("amp_pct"),
        pl.lit(today).alias("d1"),
    ])
    rows.append(x.select(["d1", "symbol", "auc_ratio", "amp_pct", "consecutive_limit_ups",
                          "turnover_rate", "r_open", "r_close"]))

f = pl.concat(rows)
print(f"样本: {f.height} 条  {f['d1'].n_unique()} 天")
f = f.filter(pl.col("auc_ratio").is_finite() & (pl.col("auc_ratio") < 5))
print(f"清洗后: {f.height} 条")

# ---------- 全体样本 ----------
print("\n" + "=" * 68)
print("1. 竞价量能占比 vs 次日收益（全体涨停股）")
print("=" * 68)
rs = []
for dt, g in f.group_by("d1", maintain_order=True):
    if g.height < 8:
        continue
    rs.append(sp(g["auc_ratio"].to_numpy(), g["r_close"].to_numpy()))
rs = np.array([r for r in rs if not np.isnan(r)])
print(f"rho = {rs.mean():+.3f}  天数={len(rs)}  （正=放量后继续涨，负=放量是出货）")

# ---------- 只看一字板 ----------
print("\n" + "=" * 68)
print("2. 只看一字板（振幅<1%）—— 这是竞价量能最有用的场景")
print("=" * 68)
y = f.filter(pl.col("amp_pct") < 1)
print(f"样本 {y.height} 条")
if y.height >= 30:
    rs2 = []
    for dt, g in y.group_by("d1", maintain_order=True):
        if g.height < 5:
            continue
        rs2.append(sp(g["auc_ratio"].to_numpy(), g["r_close"].to_numpy()))
    rs2 = np.array([r for r in rs2 if not np.isnan(r)])
    if len(rs2):
        print(f"rho = {rs2.mean():+.3f}  天数={len(rs2)}")

    # 分组看
    y2 = y.with_columns((pl.col("auc_ratio").rank().over("d1") / pl.len().over("d1")).alias("aq"))
    y2 = y2.with_columns(
        pl.when(pl.col("aq") <= 0.33).then(pl.lit("低竞价量"))
        .when(pl.col("aq") >= 0.67).then(pl.lit("高竞价量"))
        .otherwise(pl.lit("中")).alias("grp"))
    print(y2.group_by("grp").agg([
        pl.len().alias("n"),
        pl.col("auc_ratio").median().round(4).alias("量能占比中位"),
        pl.col("r_open").mean().round(2).alias("次日开盘"),
        pl.col("r_close").mean().round(2).alias("次日收盘"),
        (pl.col("r_open") > 0).mean().round(3).alias("高开率"),
    ]).sort("grp").write_csv(None))

# ---------- 分层：竞价量能分档 ----------
print("\n" + "=" * 68)
print("3. 竞价量能占比分档（全体涨停股）")
print("=" * 68)
f2 = f.with_columns((pl.col("auc_ratio").rank().over("d1") / pl.len().over("d1")).alias("aq"))
f2 = f2.with_columns(
    pl.when(pl.col("aq") <= 0.2).then(pl.lit("Q1最低"))
    .when(pl.col("aq") <= 0.4).then(pl.lit("Q2"))
    .when(pl.col("aq") <= 0.6).then(pl.lit("Q3"))
    .when(pl.col("aq") <= 0.8).then(pl.lit("Q4"))
    .otherwise(pl.lit("Q5最高")).alias("grp"))
print(f2.group_by("grp").agg([
    pl.len().alias("n"),
    pl.col("auc_ratio").median().round(4).alias("量能占比"),
    pl.col("r_open").mean().round(2).alias("次日开盘"),
    pl.col("r_close").mean().round(2).alias("次日收盘"),
    (pl.col("r_close") > 0).mean().round(3).alias("收红率"),
]).sort("grp").write_csv(None))

f.write_parquet("D:/TSP/打板/reports/_auction_ratio.parquet")
print("\n已保存 reports/_auction_ratio.parquet")
