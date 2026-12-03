# -*- coding: utf-8 -*-
"""龙头战法 · 第六步：给「缩量」因子做可买性拷问。

第五步发现缩量(成交额 < 前日 0.8)是全场最强因子：+5.4%，8 年 6 环境逐年一致。
但缩量涨停最朴素的经济含义是「没人卖」——没人卖就代表挂单也买不到。
如果不排除这个解释，这条规律在实盘上等于零。

本步用日线能拿到的三种「买得到」证据：
  1. 开盘价显著低于涨停价 → 开盘有窗口（最硬的证据）
  2. 最低价显著低于涨停价 → 盘中有过打开
  3. 振幅 > 2% → 当日有过波动区间

只要三条都不满足，就是「快速封死、全天无窗口」，无论收益多高都不可执行。
"""
import polars as pl
import numpy as np

DATA = "D:/TSP/data"
p = pl.read_parquet("D:/TSP/打板/reports/_leader_panel.parquet")

inst = pl.read_parquet(f"{DATA}/instruments/instruments.parquet").select(
    ["symbol", "name", "float_shares"])
p = p.join(inst, on="symbol", how="left")
lf = pl.scan_parquet(f"{DATA}/kline_daily_enriched/**/*.parquet", hive_partitioning=True)
amt = (lf.select(["symbol", "date", "amount", "open", "high", "low", "close"]).collect()
       .with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
       .sort(["symbol", "date"])
       .with_columns(pl.col("amount").shift(1).over("symbol").alias("amt_prev")))
p = p.join(amt.select(["symbol", "date", "amt_prev"]), on=["symbol", "date"], how="left")
p = p.with_columns([
    pl.col("name").str.contains("ST").fill_null(False).alias("is_st"),
    (pl.col("amt_yi") * 1e8 / pl.col("amt_prev")).alias("vol_ratio"),
    # 开盘缺口：开盘价相对涨停收盘价的折价（%）
    ((pl.col("close") - pl.col("open")) / pl.col("close") * 100).alias("open_gap_pct"),
    # 最低价折价（%），代表盘中打开过的深度
    ((pl.col("close") - pl.col("low")) / pl.col("close") * 100).alias("low_gap_pct"),
])

BASE = ((~pl.col("is_st")) & (~pl.col("yizi")) & (pl.col("amt_yi") >= 1.0)
        & (pl.col("symbol").str.starts_with("60") | pl.col("symbol").str.starts_with("00")
           | pl.col("symbol").str.starts_with("30")))
SHRINK = pl.col("vol_ratio") < 0.8

print("=" * 100)
print("1. 缩量涨停的可买性画像（3板为例，各量能档对比）")
print("=" * 100)
recs = []
for b in (2, 3, 4):
    for vlab, vc in [("缩量<0.8", SHRINK), ("平量0.8-1.2", pl.col("vol_ratio").is_between(0.8, 1.2)),
                     ("放量>1.2", pl.col("vol_ratio") > 1.2)]:
        s = p.filter(BASE & (pl.col("consecutive_limit_ups") == b) & vc)
        if s.height < 20:
            continue
        recs.append({"板数": b, "量能": vlab, "n": s.height,
                     "开盘即封占比": round((s["open_gap_pct"] < 0.3).mean(), 3),
                     "全天无窗口占比": round(((s["open_gap_pct"] < 0.3)
                                       & (s["low_gap_pct"] < 0.3)).mean(), 3),
                     "振幅>2%占比": round((s["amp_pct"] > 2).mean(), 3)
                     if "amp_pct" in s.columns else round((s["amp"] / s["close"] * 100 > 2).mean(), 3),
                     "次日高开%": round(s["r_gap"].mean(), 2)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("2. 关键：缩量 + 确实买得到（开盘有缺口 or 盘中打开过）还剩多少")
print("=" * 100)
BUYABLE = (pl.col("open_gap_pct") >= 1.0) | (pl.col("low_gap_pct") >= 2.0)
recs = []
for b in (2, 3, 4):
    for lab, c in [("缩量 全部", SHRINK),
                   ("缩量 + 可买(开盘缺口>=1%或盘中打开>=2%)", SHRINK & BUYABLE),
                   ("缩量 + 开盘缺口>=2%", SHRINK & (pl.col("open_gap_pct") >= 2.0)),
                   ("放量 + 可买", (~SHRINK) & BUYABLE)]:
        s = p.filter(BASE & (pl.col("consecutive_limit_ups") == b) & c)
        if s.height < 10:
            continue
        g = s["r_gap"].drop_nulls()
        recs.append({"板数": b, "条件": lab, "n": s.height, "天数": s["date"].n_unique(),
                     "日均": round(s.height / s["date"].n_unique(), 2),
                     "次日高开%": round(g.mean(), 2),
                     "高开率": round((g > 0).mean(), 3),
                     "中位数%": round(g.median(), 2),
                     "5%分位%": round(float(np.percentile(g.to_numpy(), 5)), 2)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("3. 可买性分档 × 缩量（3板）：收益随「买到难度」怎么变")
print("=" * 100)
s3 = p.filter(BASE & (pl.col("consecutive_limit_ups") == 3) & SHRINK)
recs = []
for lab, c in [("全天无窗口(买不到)", pl.col("open_gap_pct") < 0.3),
               ("开盘缺口 0.3-1%", pl.col("open_gap_pct").is_between(0.3, 1.0)),
               ("开盘缺口 1-3%", pl.col("open_gap_pct").is_between(1.0, 3.0)),
               ("开盘缺口 3-6%", pl.col("open_gap_pct").is_between(3.0, 6.0)),
               ("开盘缺口 >=6%", pl.col("open_gap_pct") >= 6.0)]:
    s = s3.filter(c)
    if s.height < 5:
        continue
    g = s["r_gap"].drop_nulls()
    recs.append({"可买性": lab, "n": s.height, "次日高开%": round(g.mean(), 2),
                 "高开率": round((g > 0).mean(), 3), "中位数%": round(g.median(), 2)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("4. 可买池内的时间外推（缩量+可买，各板数）")
print("=" * 100)
pp = p.with_columns(pl.col("date").str.slice(0, 4).cast(pl.Int32).alias("yr"))
recs = []
for b in (2, 3, 4, 5):
    for seg, nm in [(pl.col("yr") <= 2022, "2019-2022"), (pl.col("yr") >= 2023, "2023-2026")]:
        s = pp.filter(BASE & (pl.col("consecutive_limit_ups") == b) & SHRINK & BUYABLE & seg)
        if s.height < 10:
            continue
        g = s["r_gap"].drop_nulls()
        recs.append({"区间": nm, "板数": b, "n": s.height, "天数": s["date"].n_unique(),
                     "日均": round(s.height / s["date"].n_unique(), 2),
                     "次日高开%": round(g.mean(), 2),
                     "高开率": round((g > 0).mean(), 3),
                     "中位数%": round(g.median(), 2)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("5. 可买池内分环境（缩量+可买，全部板数 2-5）")
print("=" * 100)
recs = []
for ph in sorted(p["phase"].drop_nulls().unique().to_list()):
    s = p.filter(BASE & pl.col("consecutive_limit_ups").is_between(2, 5) & SHRINK & BUYABLE
                 & (pl.col("phase") == ph))
    if s.height < 8:
        continue
    g = s["r_gap"].drop_nulls()
    recs.append({"环境": ph, "n": s.height, "次日高开%": round(g.mean(), 2),
                 "高开率": round((g > 0).mean(), 3), "中位数%": round(g.median(), 2)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("6. 主线标签在「缩量+可买」之上还有没有增量")
print("=" * 100)
BM = BASE & SHRINK & BUYABLE & pl.col("consecutive_limit_ups").is_between(2, 5)
recs = []
for lab, c in [("不限", pl.lit(True)),
               ("L3主线内最高板", pl.col("tag") == "L3主线内最高板"),
               ("L2主线龙头", pl.col("tag") == "L2主线龙头"),
               ("非主线", (pl.col("tag") != "L3主线内最高板") & (pl.col("tag") != "L2主线龙头"))]:
    s = p.filter(BM & c)
    if s.height < 8:
        continue
    g = s["r_gap"].drop_nulls()
    recs.append({"口径": lab, "n": s.height, "天数": s["date"].n_unique(),
                 "日均": round(s.height / s["date"].n_unique(), 2),
                 "次日高开%": round(g.mean(), 2),
                 "高开率": round((g > 0).mean(), 3),
                 "中位数%": round(g.median(), 2)})
print(pl.DataFrame(recs).write_csv(None))
