# -*- coding: utf-8 -*-
"""按打板正确口径验证评分：涨停价买入，看次日开盘/收盘卖出与连板率。"""
import os
import polars as pl

DATA = "D:/TSP/data"
df = pl.read_parquet("D:/TSP/打板/reports/_backtest_limitup.parquet")
df = df.filter(pl.col("date") >= "2026-11-16")
print("样本:", df.height, "天:", df["date"].n_unique())

all_d = sorted(x.split("=")[1] for x in os.listdir(f"{DATA}/kline_daily_enriched")
               if x.startswith("date="))

parts = []
for dt in df["date"].unique().to_list():
    if dt not in all_d:
        continue
    i = all_d.index(dt)
    if i + 1 >= len(all_d):
        continue
    nd = all_d[i + 1]
    today = pl.read_parquet(f"{DATA}/kline_daily_enriched/date={dt}/part.parquet").select(
        ["symbol", pl.col("close").alias("buy_price")])
    nxt = pl.read_parquet(f"{DATA}/kline_daily_enriched/date={nd}/part.parquet").select([
        "symbol",
        pl.col("open").alias("n_open"),
        pl.col("close").alias("n_close"),
        pl.col("high").alias("n_high"),
        pl.col("low").alias("n_low"),
        pl.col("consecutive_limit_ups").alias("n_board"),
    ])
    # 再来一天（T+2），看接力空间
    if i + 2 < len(all_d):
        t2 = pl.read_parquet(f"{DATA}/kline_daily_enriched/date={all_d[i + 2]}/part.parquet").select([
            "symbol", pl.col("close").alias("t2_close"), pl.col("open").alias("t2_open")])
    else:
        t2 = None

    sub = df.filter(pl.col("date") == dt).join(today, on="symbol", how="inner").join(nxt, on="symbol", how="inner")
    if t2 is not None:
        sub = sub.join(t2, on="symbol", how="left")
    else:
        sub = sub.with_columns([
            pl.lit(None, dtype=pl.Float64).alias("t2_close"),
            pl.lit(None, dtype=pl.Float64).alias("t2_open"),
        ])
    parts.append(sub.with_columns(pl.lit(dt).alias("d1")))

f = pl.concat(parts)
# 买入价 = 当日涨停收盘价（打板成交价）
f = f.with_columns([
    (pl.col("n_open") / pl.col("buy_price") - 1).mul(100).alias("r_next_open"),
    (pl.col("n_close") / pl.col("buy_price") - 1).mul(100).alias("r_next_close"),
    (pl.col("n_high") / pl.col("buy_price") - 1).mul(100).alias("r_next_high"),
    (pl.col("n_low") / pl.col("buy_price") - 1).mul(100).alias("r_next_low"),
    (pl.col("n_board") >= 2).alias("is_lianban"),
    ((pl.col("n_board") >= 2) & (pl.col("n_open") >= pl.col("buy_price") * 1.095)).alias("yi_zi_next"),
])
if "t2_close" in f.columns:
    f = f.with_columns((pl.col("t2_close") / pl.col("buy_price") - 1).mul(100).alias("r_t2"))
    f = f.with_columns((pl.col("n_close") / pl.col("buy_price") - 1).mul(100).alias("r_t1"))
    f = f.with_columns(pl.max_horizontal("r_t1", "r_t2").alias("r_best_2d"))

f.write_parquet("D:/TSP/打板/reports/_backtest_daban.parquet")

f = f.with_columns((pl.col("score").rank(descending=True).over("d1") / pl.len().over("d1")).alias("s_pct"))
g = f.with_columns(
    pl.when(pl.col("s_pct") <= 0.2).then(pl.lit("TOP20"))
    .when(pl.col("s_pct") >= 0.8).then(pl.lit("BOT20"))
    .otherwise(pl.lit("MID")).alias("grp"))

print("\n=== 按评分分组（打板口径：涨停价买入）===")
print(g.group_by("grp").agg([
    pl.len().alias("n"),
    pl.col("r_next_open").mean().round(2).alias("次日开盘卖"),
    pl.col("r_next_close").mean().round(2).alias("次日收盘卖"),
    pl.col("r_next_high").mean().round(2).alias("次日最高"),
    pl.col("is_lianban").mean().round(3).alias("连板率"),
    (pl.col("r_next_open") > 0).mean().round(3).alias("高开概率"),
    (pl.col("r_next_open") < -3).mean().round(3).alias("低开3%+概率"),
]).sort("grp").write_csv(None))

if "r_best_2d" in f.columns:
    print("\n=== 持有2日最优卖点 ===")
    print(g.group_by("grp").agg([
        pl.len().alias("n"),
        pl.col("r_best_2d").mean().round(2).alias("2日最优"),
        (pl.col("r_best_2d") > 0).mean().round(3).alias("2日盈利概率"),
    ]).sort("grp").write_csv(None))
