# -*- coding: utf-8 -*-
"""龙头战法 · 第三步：成交假设检验（最关键的一步）。

前两步给出的 3% 单笔隔夜收益，全部建立在「T 日以涨停价买到」这个假设上。
涨停价买入要靠排队，实际能不能买到，取决于封板时间和封单强度。

本步用本机分钟库（400 个交易日，2023-01 起）回答：
  1. 封板越早 → 越难买 → 次日高开是否也越高？（难度与收益是否正相关）
  2. 用「封板后成交额占比」区分「封死买不进」和「反复开板买得到」
  3. 按可成交性分档，看剩余收益还剩多少

口径：与 validate_leader.py 一致，T 日涨停价买入 → T+1 开盘卖出。
"""
import os
import polars as pl
import numpy as np

DATA = "D:/TSP/data"
PANEL = "D:/TSP/打板/reports/_leader_panel.parquet"
p = pl.read_parquet(PANEL)

mdays = sorted(x.split("=")[1] for x in os.listdir(f"{DATA}/kline_minute")
               if x.startswith("date="))
print(f"分钟库: {len(mdays)} 天  {mdays[0]} ~ {mdays[-1]}")

core = p.filter(pl.col("tag").is_in(["L2主线龙头", "L3主线内最高板", "L1全场最高板",
                                     "CTRL全部涨停"]))
core_days = [d for d in mdays if d in set(core["date"].to_list())]
print(f"与面板重叠: {len(core_days)} 天")

rows = []
for i, dt in enumerate(core_days):
    day = core.filter((pl.col("date") == dt) & ~pl.col("yizi"))
    if day.height == 0:
        continue
    syms = day["symbol"].to_list()
    try:
        m = pl.read_parquet(f"{DATA}/kline_minute/date={dt}/part.parquet")
    except Exception:
        continue
    if "symbol" not in m.columns:
        continue
    m = m.filter(pl.col("symbol").is_in(syms))
    if m.height == 0:
        continue
    # 只看连续竞价（9:31-15:00，剔除集合竞价那一根）
    m = m.filter((pl.col("datetime").dt.hour().cast(pl.Int32) * 60
                  + pl.col("datetime").dt.minute().cast(pl.Int32)).is_between(571, 900))
    hi = day.select(["symbol", pl.col("high").alias("day_high")])
    m = m.join(hi, on="symbol", how="left").sort(["symbol", "datetime"])
    m = m.with_columns([
        (pl.col("close") >= pl.col("day_high") - 0.011).alias("sealed"),
        (pl.col("low") < pl.col("day_high") * 0.997).alias("opened"),
    ])
    for g in m.partition_by("symbol", maintain_order=True):
        n = g.height
        if n < 30:
            continue
        sealed = g["sealed"].to_list()
        opened = g["opened"].to_list()
        amts = g["amount"].to_list()
        tot = sum(a or 0 for a in amts)
        fi = next((j for j, s in enumerate(sealed) if s), None)
        if fi is None:
            continue
        # 炸板次数
        breaks, was = 0, False
        for j in range(n):
            if sealed[j]:
                was = True
            elif was and opened[j]:
                breaks += 1
                was = False
        # 封板后成交额占比：越低 = 封得越死 = 越难买到
        seal_amt = sum((a or 0) for a, s in zip(amts, sealed) if s)
        rows.append({
            "date": dt, "symbol": g["symbol"][0],
            "first_seal_min": fi + 1,
            "breaks": breaks,
            "seal_amt_ratio": round(seal_amt / tot, 4) if tot else 0.0,
            "amt_yi": round(tot / 1e8, 2),
            "n_bars": n,
        })

mm = pl.DataFrame(rows)
print(f"匹配到分钟数据的龙头样本: {mm.height} 条")

d = core.join(mm, on=["date", "symbol"], how="inner").filter(~pl.col("yizi"))
print(f"用于分析的样本: {d.height} 条 / {d['date'].n_unique()} 天")

print("\n" + "=" * 100)
print("1. 封板时间 vs 次日高开（越早封 = 越难买，是否也越赚？）")
print("=" * 100)
d = d.with_columns(
    pl.when(pl.col("first_seal_min") <= 30).then(pl.lit("A 开盘30分钟内"))
    .when(pl.col("first_seal_min") <= 60).then(pl.lit("B 30-60分钟"))
    .when(pl.col("first_seal_min") <= 120).then(pl.lit("C 1-2小时"))
    .when(pl.col("first_seal_min") <= 180).then(pl.lit("D 2-3小时"))
    .otherwise(pl.lit("E 尾盘")).alias("seal_bucket"))

recs = []
for b in sorted(d["seal_bucket"].drop_nulls().unique().to_list()):
    for t in ["L2主线龙头", "CTRL全部涨停"]:
        s = d.filter((pl.col("seal_bucket") == b) & (pl.col("tag") == t))
        if s.height < 10:
            continue
        g = s["r_gap"].drop_nulls()
        recs.append({"封板时段": b, "口径": t, "n": s.height,
                     "次日高开%": round(g.mean(), 2),
                     "高开率": round((g > 0).mean(), 3),
                     "中位数%": round(g.median(), 2),
                     "封板后成交占比": round(s["seal_amt_ratio"].mean(), 3)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("2. 可成交性分档（封板后成交额占比 越低=越封死=越买不到）")
print("=" * 100)
recs = []
for t in ["L2主线龙头", "L3主线内最高板", "CTRL全部涨停"]:
    s0 = d.filter(pl.col("tag") == t)
    if s0.height < 20:
        continue
    for lab, cond in [("全部", pl.lit(True)),
                      ("封死后仍有成交(占比>=5%)", pl.col("seal_amt_ratio") >= 0.05),
                      ("封死后大量成交(占比>=15%)", pl.col("seal_amt_ratio") >= 0.15),
                      ("炸板>=1次(买得到)", pl.col("breaks") >= 1),
                      ("炸板>=1次 且 占比>=10%", (pl.col("breaks") >= 1) & (pl.col("seal_amt_ratio") >= 0.10))]:
        s = s0.filter(cond)
        if s.height < 8:
            continue
        g = s["r_gap"].drop_nulls()
        recs.append({"口径": t, "可成交性": lab, "n": s.height,
                     "次日高开%": round(g.mean(), 2),
                     "高开率": round((g > 0).mean(), 3),
                     "中位数%": round(g.median(), 2)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("3. 最严格的「真实可买」条件叠加")
print("=" * 100)
strict = ((pl.col("breaks") >= 1) & (pl.col("seal_amt_ratio") >= 0.10)
          & (pl.col("amt_yi") >= 1))
recs = []
for t in ["L2主线龙头", "L3主线内最高板", "L1全场最高板", "CTRL全部涨停"]:
    s = d.filter(strict & (pl.col("tag") == t))
    if s.height < 5:
        recs.append({"口径": t, "n": s.height, "备注": "样本不足"})
        continue
    g = s["r_gap"].drop_nulls()
    recs.append({"口径": t, "n": s.height, "天数": s["date"].n_unique(),
                 "次日高开%": round(g.mean(), 2),
                 "高开率": round((g > 0).mean(), 3),
                 "中位数%": round(g.median(), 2),
                 "备注": ""})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("4. 单龙头的逐年表现（严格可买条件，最接近实盘）")
print("=" * 100)
sd = d.filter(strict & (pl.col("tag") == "L2主线龙头")).with_columns(
    pl.col("date").str.slice(0, 4).alias("yr"))
recs = []
for yr in sorted(sd["yr"].unique().to_list()):
    s = sd.filter(pl.col("yr") == yr)
    g = s["r_gap"].drop_nulls()
    if g.len() < 3:
        continue
    recs.append({"年": int(yr), "n": s.height, "次日高开%": round(g.mean(), 2),
                 "高开率": round((g > 0).mean(), 3), "中位数%": round(g.median(), 2)})
print(pl.DataFrame(recs).write_csv(None))
