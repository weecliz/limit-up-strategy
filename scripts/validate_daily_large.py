# -*- coding: utf-8 -*-
"""大样本交叉环境验证：用 1700 天日线，检验「低换手」等因子是否跨环境稳定。

动机：v3 的最大风险是「低换手好」可能只是修复期特征（10天里9天repair）。
      日线没有分钟级的封板时间/炸板次数，但有换手率和封板形态，
      足以检验换手率因子在退潮期/主升期是否反转。

日线可得因子：
  turn      换手率（越低越好？）
  seal_soft 收盘/最高，接近1=封板结实
  amp       振幅（越小越稳）
  amount    成交额
  board     连板数
"""
import os
import polars as pl
import numpy as np

DATA = "D:/TSP/data"
OUT = "D:/TSP/打板/reports/_daily_factors.parquet"

days = sorted(x.split("=")[1] for x in os.listdir(f"{DATA}/kline_daily_enriched")
              if x.startswith("date="))
print(f"日线可用: {len(days)} 天  {days[0]} ~ {days[-1]}")

regime = pl.read_parquet(f"{DATA}/regime_history/part.parquet").select(
    ["date", "phase", "state", "score", "limit_up", "seal_rate"]
).with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
regime = regime.rename({"score": "mkt_score"})
phase_map = dict(zip(regime["date"].to_list(), regime["phase"].to_list()))

# 只处理有 regime 记录的日子
use = [d for d in days if d in phase_map]
print(f"有环境记录: {len(use)} 天")


def sp(x, y):
    if len(x) < 5:
        return np.nan
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return np.corrcoef(rx, ry)[0, 1]


cache = {}
def load(dt):
    if dt not in cache:
        cache[dt] = pl.read_parquet(
            f"{DATA}/kline_daily_enriched/date={dt}/part.parquet").select(
            ["symbol", "open", "high", "low", "close", "amount", "turnover_rate",
             "consecutive_limit_ups"])
        # 缓存太多会爆内存，只留最近用的 30 个
        if len(cache) > 30:
            for k in list(cache.keys())[:10]:
                del cache[k]
    return cache[dt]


rows = []
for i in range(1, len(use) - 1):
    today, nxt, prev = use[i], use[i + 1], use[i - 1]
    d = load(today)
    if d.height < 100:
        continue
    dp = load(prev).select(["symbol", pl.col("close").alias("prev_close")])
    dn = load(nxt).select(["symbol", pl.col("open").alias("n_open"),
                           pl.col("close").alias("n_close"),
                           pl.col("consecutive_limit_ups").alias("n_board")])
    d = d.join(dp, on="symbol", how="left").join(dn, on="symbol", how="left")
    # 排除北交所：30% 涨跌停规则与沪深不同，波动率约 2.25 倍，混入会污染因子检验
    lu = d.filter((pl.col("consecutive_limit_ups") >= 1) & pl.col("n_open").is_not_null()
                  & ~pl.col("symbol").str.ends_with(".BJ"))
    if lu.height < 15:
        continue
    lu = lu.with_columns([
        (pl.col("close") / pl.col("prev_close") - 1).mul(100).alias("pct"),
        (pl.col("close") / pl.col("high")).alias("seal_soft"),      # 1=收在最高
        ((pl.col("high") - pl.col("low")) / pl.col("prev_close") * 100).alias("amp"),
        (pl.col("amount") / 1e8).alias("amt_yi"),
        (pl.col("n_open") / pl.col("close") - 1).mul(100).alias("r_next_open"),
        (pl.col("n_close") / pl.col("close") - 1).mul(100).alias("r_next_close"),
        (pl.col("n_board") >= 2).alias("is_lianban"),
        pl.lit(today).alias("d1"),
        pl.lit(phase_map[today]).alias("phase"),
    ])
    rows.append(lu.select(["d1", "phase", "symbol", "turnover_rate", "seal_soft",
                           "amp", "amt_yi", "consecutive_limit_ups",
                           "r_next_open", "r_next_close", "is_lianban"]))

f = pl.concat(rows)
f.write_parquet(OUT)
print(f"\n样本: {f.height} 条  交易日: {f['d1'].n_unique()}")

# ---------- 逐日截面 rho ----------
print("\n" + "=" * 72)
print("1. 日线因子逐日截面 rho（vs 次日开盘）")
print("=" * 72)
FACTORS = {
    "turnover_rate": "换手率",
    "seal_soft": "封板结实度",
    "amp": "振幅",
    "amt_yi": "成交额",
    "consecutive_limit_ups": "连板数",
}
print(f"{'因子':<14}{'rho均值':>10}{'正天占比':>10}{'std':>8}{'n天'}")
print("-" * 72)
for col, lab in FACTORS.items():
    rs = []
    for dt, g in f.group_by("d1", maintain_order=True):
        if g.height < 15:
            continue
        rs.append(sp(g[col].to_numpy(), g["r_next_open"].to_numpy()))
    rs = np.array([r for r in rs if not np.isnan(r)])
    print(f"{lab:<14}{rs.mean():>+10.3f}{(rs>0).mean()*100:>9.1f}%{rs.std():>8.3f}{len(rs):>6}")

# ---------- 分环境 ----------
print("\n" + "=" * 72)
print("2. 分市场环境（核心：检验低换手是否在所有环境都成立）")
print("=" * 72)
recs = []
for dt, g in f.group_by("d1", maintain_order=True):
    if g.height < 15:
        continue
    r_turn = sp(g["turnover_rate"].to_numpy(), g["r_next_open"].to_numpy())
    r_seal = sp(g["seal_soft"].to_numpy(), g["r_next_open"].to_numpy())
    recs.append({"d1": dt, "phase": g["phase"][0],
                 "r_turn": r_turn, "r_seal": r_seal, "n": g.height})
daily = pl.DataFrame(recs)

print(f"{'环境':<16}{'天数':>7}{'换手rho':>11}{'封板rho':>11}{'换手正天%':>11}")
print("-" * 72)
for ph in daily["phase"].unique().sort().to_list():
    s = daily.filter(pl.col("phase") == ph)
    print(f"{str(ph):<16}{s.height:>7}{s['r_turn'].mean():>+11.3f}"
          f"{s['r_seal'].mean():>+11.3f}{(s['r_turn'] > 0).mean()*100:>10.1f}%")

# ---------- 低换手分位收益（按环境）----------
print("\n" + "=" * 72)
print("3. 换手率分位 × 市场环境 的次日收益")
print("=" * 72)
out = []
for dt, g in f.group_by("d1", maintain_order=True):
    if g.height < 15:
        continue
    out.append(g.with_columns((pl.col("turnover_rate").rank() / g.height).alias("tq")))
d = pl.concat(out).with_columns(
    pl.when(pl.col("tq") <= 0.33).then(pl.lit("低换手"))
    .when(pl.col("tq") >= 0.67).then(pl.lit("高换手"))
    .otherwise(pl.lit("中"))).with_columns(pl.lit(0).alias("_"))
d = pl.concat(out).with_columns(
    pl.when(pl.col("tq") <= 0.33).then(pl.lit("低换手"))
    .when(pl.col("tq") >= 0.67).then(pl.lit("高换手"))
    .otherwise(pl.lit("中")).alias("g"))
print(d.group_by(["phase", "g"]).agg([
    pl.len().alias("n"),
    pl.col("r_next_open").mean().round(2).alias("次日开盘"),
    (pl.col("r_next_open") > 0).mean().round(3).alias("高开率"),
    pl.col("is_lianban").mean().round(3).alias("连板率"),
]).sort(["phase", "g"]).write_csv(None))

d.write_parquet(OUT)
