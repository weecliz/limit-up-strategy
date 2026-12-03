# -*- coding: utf-8 -*-
"""龙头战法 · 第十二步：集中度检验（结论是否被两天行情主导）。

第十一步的「晚封+低换手」样本 371 笔，但 11-27 单日就占了 251 笔，
11-23 占 44 笔，其余每天只有 1-13 笔。这意味着 +1.84% 可能只是「11-27 那天的行情好」。

检验方法：
  1. 逐日等权（每天权重相同，不受当天涨停家数影响）——这是组合的真实口径
  2. 留一天法（LOO）：去掉每一天，看均值是否还为正
  3. 按「当天涨停家数」分层：是普涨日才有效，还是分化日也有效
  4. 与当天全市场涨停股平均表现做差（剔除大盘因素）
"""
import os
import polars as pl
import numpy as np

DATA = "D:/TSP/data"
mdays = sorted(x.split("=")[1] for x in os.listdir(f"{DATA}/kline_minute")
               if x.startswith("date="))
full = []
for dt in mdays:
    try:
        m = pl.read_parquet(f"{DATA}/kline_minute/date={dt}/part.parquet")
    except Exception:
        continue
    if m["symbol"].n_unique() > 3000:
        full.append(dt)

inst = pl.read_parquet(f"{DATA}/instruments/instruments.parquet").select(["symbol", "name", "float_shares"])
lf = pl.scan_parquet(f"{DATA}/kline_daily_enriched/**/*.parquet", hive_partitioning=True)
allk = (lf.select(["symbol", "date", "open", "high", "low", "close", "amount",
                   "turnover_rate", "consecutive_limit_ups"]).collect()
        .with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
        .filter(~pl.col("symbol").str.ends_with(".BJ")).sort(["symbol", "date"]))
allk = allk.with_columns([
    pl.col("close").shift(1).over("symbol").alias("prev_close"),
    pl.col("open").shift(-1).over("symbol").alias("n_open"),
    pl.col("consecutive_limit_ups").shift(1).over("symbol").alias("y_board"),
]).join(inst, on="symbol", how="left")

rows = []
for dt in full:
    day = allk.filter((pl.col("date") == dt) & pl.col("prev_close").is_not_null()
                      & pl.col("n_open").is_not_null() & (pl.col("amount") >= 1e8)
                      & ~pl.col("name").str.contains("ST").fill_null(False))
    if day.height == 0:
        continue
    day = day.with_columns(
        pl.when(pl.col("symbol").str.starts_with("30") | pl.col("symbol").str.starts_with("68"))
        .then(pl.col("prev_close") * 1.20).otherwise(pl.col("prev_close") * 1.10)
        .round(2).alias("lu_price"))
    m = pl.read_parquet(f"{DATA}/kline_minute/date={dt}/part.parquet")
    m = m.filter(pl.col("symbol").is_in(day["symbol"].to_list()))
    mins = (pl.col("datetime").dt.hour().cast(pl.Int32) * 60
            + pl.col("datetime").dt.minute().cast(pl.Int32))
    m = m.filter(mins.is_between(571, 900)).sort(["symbol", "datetime"])
    if m.height == 0:
        continue
    lim = day.select(["symbol", "lu_price", pl.col("close").alias("d_close"),
                      pl.col("open").alias("d_open"), "prev_close", "n_open",
                      "turnover_rate", "y_board", "float_shares"])
    m = m.join(lim, on="symbol", how="inner")
    m = m.with_columns((pl.col("high") >= pl.col("lu_price") - 0.011).alias("touch"))
    for g in m.partition_by("symbol", maintain_order=True):
        tl = g["touch"].to_list()
        if not any(tl):
            continue
        fi = next(j for j, t in enumerate(tl) if t)
        r = g.row(0, named=True)
        buy = float(r["lu_price"])
        if float(r["d_open"]) >= buy - 0.011:
            continue
        rows.append({"date": dt, "symbol": r["symbol"],
                     "board": int(r["y_board"] or 0) + 1,
                     "sealed": bool(float(r["d_close"]) >= buy - 0.011),
                     "first_touch_min": fi + 1,
                     "ret": (float(r["n_open"]) / buy - 1) * 100,
                     "turnover_rate": r["turnover_rate"],
                     "cap_yi": float(r["float_shares"] or 0) * buy / 1e8})

d = pl.DataFrame(rows)
# 当天全市场触板股平均（作为大盘对照）
day_ref = d.group_by("date").agg(pl.col("ret").mean().alias("day_all"),
                                 pl.len().alias("day_n"),
                                 pl.col("sealed").mean().alias("day_seal_rate"))
d = d.join(day_ref, on="date", how="left")
d = d.with_columns((pl.col("ret") - pl.col("day_all")).alias("excess"))

med = d["turnover_rate"].median()
SEL = d.filter((pl.col("first_touch_min") > 120) & (pl.col("turnover_rate") <= med))
print(f"「晚封+低换手」样本 {SEL.height} 笔 / {SEL['date'].n_unique()} 天")
print(f"整体均值 {SEL['ret'].mean():+.2f}%")

print("\n" + "=" * 100)
print("1. 逐日明细 + 逐日等权（组合真实口径）")
print("=" * 100)
recs = []
for dt, g in SEL.group_by("date", maintain_order=True):
    recs.append({"日期": str(dt).strip("()',"), "笔数": int(g.height),
                 "当天全市场触板笔数": int(g["day_n"][0]),
                 "成功率": round(float(g["sealed"].mean()), 2),
                 "本组均值%": round(float(g["ret"].mean()), 2),
                 "全市场均值%": round(float(g["day_all"][0]), 2),
                 "超额%": round(float(g["ret"].mean() - g["day_all"][0]), 2)})
tab = pl.DataFrame(recs)
print(tab.write_csv(None))
daily = np.array([r["本组均值%"] for r in recs])
wt = np.array([r["笔数"] for r in recs], dtype=float)
print(f"\n  逐笔等权均值 : {SEL['ret'].mean():+.2f}%   (被大样本日主导)")
print(f"  逐日等权均值 : {daily.mean():+.2f}%   ← 组合真实口径")
print(f"  逐日加权(按笔数): {(daily*wt).sum()/wt.sum():+.2f}%")
print(f"  逐日胜率     : {(daily>0).mean():.1%}")

print("\n" + "=" * 100)
print("2. 留一天法 (LOO)：去掉任意一天后，逐日等权均值")
print("=" * 100)
for i, r in enumerate(recs):
    keep = np.delete(daily, i)
    print(f"  去掉 {r['日期']} ({r['笔数']}笔): 逐日等权 {keep.mean():+.2f}%")

print("\n" + "=" * 100)
print("3. 集中度：11-27 之外还剩多少")
print("=" * 100)
big = SEL.filter(pl.col("date").is_in(["2026-11-27", "2026-11-23"]))
small = SEL.filter(~pl.col("date").is_in(["2026-11-27", "2026-11-23"]))
for lab, s in [("11-27+11-23", big), ("其余 9 天", small)]:
    print(f"  {lab}: n={s.height} 成功率 {s['sealed'].mean():.1%} "
          f"均值 {s['ret'].mean():+.2f}% 超额 {s['excess'].mean():+.2f}%")

print("\n" + "=" * 100)
print("4. 按「当天触板家数」分层：普涨日 vs 分化日")
print("=" * 100)
d2 = d.with_columns(
    pl.when(pl.col("day_n") <= 30).then(pl.lit("分化日(<=30只)"))
    .when(pl.col("day_n") <= 100).then(pl.lit("中性(30-100只)"))
    .otherwise(pl.lit("普涨日(>100只)")).alias("mkt"))
recs = []
for mkt in ["分化日(<=30只)", "中性(30-100只)", "普涨日(>100只)"]:
    for lab, c in [("晚封+低换手", (pl.col("first_touch_min") > 120) & (pl.col("turnover_rate") <= med)),
                   ("全部触板", pl.lit(True))]:
        s = d2.filter((pl.col("mkt") == mkt) & c)
        if s.height < 5:
            continue
        w = s.filter(pl.col("sealed")); f = s.filter(~pl.col("sealed"))
        wr = w.height / s.height
        e = (w["ret"].mean() * wr if w.height else 0) + (f["ret"].mean() * (1 - wr) if f.height else 0)
        recs.append({"市场状态": mkt, "口径": lab, "n": s.height, "天数": s["date"].n_unique(),
                     "封板成功率": round(wr, 3),
                     "真实期望%": round(e, 2),
                     "超额%": round(s["excess"].mean(), 2)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("5. 最终诚实结论汇总")
print("=" * 100)
print(f"  日线（收盘封住样本）口径:  +5.57%/笔  ← 含存活偏差，不可执行")
print(f"  触板即买 逐笔等权:        {d['ret'].mean():+.2f}%/笔")
print(f"  晚封+低换手 逐笔等权:     {SEL['ret'].mean():+.2f}%/笔")
print(f"  晚封+低换手 逐日等权:     {daily.mean():+.2f}%/日  ← 最诚实")
print(f"  扣双边费用 0.12% 后:      {daily.mean()-0.12:+.2f}%/日")
print(f"  有效天数: {SEL['date'].n_unique()} / {d['date'].n_unique()} = "
      f"{SEL['date'].n_unique()/d['date'].n_unique():.0%}")
