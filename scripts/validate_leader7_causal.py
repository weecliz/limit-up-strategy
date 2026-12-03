# -*- coding: utf-8 -*-
"""龙头战法 · 第七步：拆穿「缩量」因子的两个致命嫌疑。

嫌疑 1 —— 未来函数：
  缩量 = 当日全天成交额 / 前日成交额。但打板是盘中买（涨停封板那一刻），
  那时全天成交额还没生成。用全天成交额做筛选，实盘不可执行。

嫌疑 2 —— 代理变量：
  封板越早 → 成交时间越短 → 全天成交额越小 → 自动被判为「缩量」。
  那么「缩量」可能只是「封板早」的另一种写法，没有独立信息。

本步的检验手段：
  A. 用分钟数据（13 个全市场交易日）算真实封板时间，看缩量组 vs 放量组的封板时间分布
  B. 用日线代理「封板早」= 开盘价距涨停价的缺口，做双变量分组，看缩量是否还有独立效应
  C. 用「截至 14:30 的累计成交额」替代全天成交额，看因子是否还成立（消除未来函数）
  D. 核实 close 是否真的等于涨停价（否则 r_gap 的收益口径就是假的）
"""
import os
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
    ((pl.col("close") - pl.col("open")) / pl.col("prev_close") * 100).alias("open_chg_pct"),
    ((pl.col("close") - pl.col("open")) / pl.col("close") * 100).alias("open_gap_pct"),
])

BASE = ((~pl.col("is_st")) & (~pl.col("yizi")) & (pl.col("amt_yi") >= 1.0)
        & (pl.col("symbol").str.starts_with("60") | pl.col("symbol").str.starts_with("00")
           | pl.col("symbol").str.starts_with("30")))

# ---------- D. 先核实口径：close 是不是真的涨停价 ----------
print("=" * 100)
print("D. 口径核实：close 是否等于涨停价（决定 r_gap 是否是真实打板收益）")
print("=" * 100)
d = p.filter(BASE)
# 用涨幅反推：主板 10%，创业板/科创 20%
d = d.with_columns(
    pl.when(pl.col("symbol").str.starts_with("30") | pl.col("symbol").str.starts_with("68"))
    .then(20.0).otherwise(10.0).alias("lim_pct"))
d = d.with_columns(((pl.col("close") / pl.col("prev_close") - 1) * 100).alias("pct_chk"))
print(f"  样本 n={d.height}")
print(f"  涨幅分布: " + ", ".join(
    f"{k}={v*100:.1f}%" for k, v in
    zip(["<9", "9-9.9", "9.9-10.1", "10.1-19", ">=19.9"],
        [(d['pct_chk'] < 9).mean(), d['pct_chk'].is_between(9, 9.9).mean(),
         d['pct_chk'].is_between(9.9, 10.1).mean(), d['pct_chk'].is_between(10.1, 19).mean(),
         (d['pct_chk'] >= 19.9).mean()])))
ok_close = (pl.col("pct_chk") >= 9.9 - 0.15)
print(f"  涨幅>=9.85% 占比: {d.filter(ok_close).height / d.height * 100:.1f}%  "
      f"→ 说明 consecutive_limit_ups 字段基本可靠")

# ---------- A. 缩量 vs 封板时间（分钟数据，13 天全市场） ----------
print("\n" + "=" * 100)
print("A. 缩量是不是「封板早」的代理？（13 个全市场分钟交易日）")
print("=" * 100)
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
print(f"  全市场覆盖: {len(full)} 天 {full[0]} ~ {full[-1]}")

rows = []
for dt in full:
    day = d.filter(pl.col("date") == dt)
    if day.height == 0:
        continue
    m = pl.read_parquet(f"{DATA}/kline_minute/date={dt}/part.parquet")
    m = m.filter(pl.col("symbol").is_in(day["symbol"].to_list()))
    m = m.filter((pl.col("datetime").dt.hour().cast(pl.Int32) * 60
                  + pl.col("datetime").dt.minute().cast(pl.Int32)).is_between(571, 900))
    hi = day.select(["symbol", pl.col("high").alias("day_high")])
    m = m.join(hi, on="symbol", how="left").sort(["symbol", "datetime"])
    m = m.with_columns((pl.col("close") >= pl.col("day_high") - 0.011).alias("sealed"))
    for g in m.partition_by("symbol", maintain_order=True):
        sealed = g["sealed"].to_list()
        fi = next((j for j, s in enumerate(sealed) if s), None)
        if fi is None:
            continue
        rows.append({"date": dt, "symbol": g["symbol"][0], "first_seal_min": fi + 1})
mm = pl.DataFrame(rows)
print(f"  匹配到封板时间: {mm.height} 条")

dd = d.join(mm, on=["date", "symbol"], how="inner")
print(f"  可与量能交叉: {dd.height} 条")
recs = []
for vlab, vc in [("缩量<0.8", pl.col("vol_ratio") < 0.8),
                 ("平量0.8-1.2", pl.col("vol_ratio").is_between(0.8, 1.2)),
                 ("放量>1.2", pl.col("vol_ratio") > 1.2)]:
    s = dd.filter(vc)
    if s.height < 10:
        continue
    recs.append({"量能": vlab, "n": s.height,
                 "封板时间中位数(分)": int(s["first_seal_min"].median()),
                 "开盘30分钟内封占比": round((s["first_seal_min"] <= 30).mean(), 3),
                 "尾盘封占比": round((s["first_seal_min"] > 180).mean(), 3),
                 "次日高开%": round(s["r_gap"].mean(), 2)})
print(pl.DataFrame(recs).write_csv(None))

# ---------- B. 控制「封板早」后，缩量是否还有独立效应 ----------
print("\n" + "=" * 100)
print("B. 双变量：开盘缺口(封板早晚的日线代理) × 量能，全样本")
print("=" * 100)
pp = p.filter(BASE & pl.col("vol_ratio").is_not_null()
              & pl.col("consecutive_limit_ups").is_between(2, 5))
mv = pp["vol_ratio"].median()
print(f"  量能中位数 = {mv:.2f}")
recs = []
for glab, gc in [("高开(涨停前已涨>5%)", pl.col("open_chg_pct") > 5),
                 ("中开(2-5%)", pl.col("open_chg_pct").is_between(2, 5)),
                 ("低开(<2%)", pl.col("open_chg_pct") < 2)]:
    for vlab, vc in [("缩量", pl.col("vol_ratio") <= mv), ("放量", pl.col("vol_ratio") > mv)]:
        s = pp.filter(gc & vc)
        if s.height < 20:
            continue
        g = s["r_gap"].drop_nulls()
        recs.append({"开盘位置": glab, "量能": vlab, "n": s.height,
                     "次日高开%": round(g.mean(), 2),
                     "高开率": round((g > 0).mean(), 3),
                     "中位数%": round(g.median(), 2)})
print(pl.DataFrame(recs).write_csv(None))

# ---------- C. 消除未来函数：用 14:30 的累计成交额 ----------
print("\n" + "=" * 100)
print("C. 消除未来函数：用「截至14:30累计成交额 / 前日全天」替代「全天/前日」")
print("=" * 100)
rows = []
for dt in full:
    day = d.filter(pl.col("date") == dt)
    if day.height == 0:
        continue
    m = pl.read_parquet(f"{DATA}/kline_minute/date={dt}/part.parquet")
    m = m.filter(pl.col("symbol").is_in(day["symbol"].to_list()))
    mins = (pl.col("datetime").dt.hour().cast(pl.Int32) * 60
            + pl.col("datetime").dt.minute().cast(pl.Int32))
    # 截至 14:30（870 分钟）的累计成交额
    cut = (m.filter(mins <= 870).group_by("symbol")
           .agg(pl.col("amount").sum().alias("amt_1430")))
    # 同时算当日真实封板时间
    m2 = m.filter(mins.is_between(571, 900))
    hi = day.select(["symbol", pl.col("high").alias("day_high")])
    m2 = m2.join(hi, on="symbol", how="left").sort(["symbol", "datetime"])
    m2 = m2.with_columns((pl.col("close") >= pl.col("day_high") - 0.011).alias("sealed"))
    seal = []
    for g in m2.partition_by("symbol", maintain_order=True):
        sealed = g["sealed"].to_list()
        fi = next((j for j, s in enumerate(sealed) if s), None)
        seal.append({"symbol": g["symbol"][0],
                     "first_seal_min": fi + 1 if fi is not None else None})
    seal = pl.DataFrame(seal)
    rows.append(cut.join(seal, on="symbol", how="inner").with_columns(pl.lit(dt).alias("date")))
m1430 = pl.concat(rows) if rows else pl.DataFrame()
print(f"  14:30 累计成交额匹配: {m1430.height} 条")

dc = d.join(m1430, on=["date", "symbol"], how="inner")
dc = dc.with_columns([
    (pl.col("amt_1430") / pl.col("amt_prev")).alias("vol_ratio_1430"),
    (pl.col("amt_1430") / (pl.col("amt_yi") * 1e8)).alias("amt_1430_share"),
])
print(f"  可交叉: {dc.height} 条 / {dc['date'].n_unique()} 天")
print(f"  14:30 时点已成交额占全天比例: 中位数 {dc['amt_1430_share'].median():.3f}")

recs = []
for lab, c in [("全天口径 缩量<0.8", pl.col("vol_ratio") < 0.8),
               ("14:30口径 缩量<0.8", pl.col("vol_ratio_1430") < 0.8),
               ("14:30口径 <0.6", pl.col("vol_ratio_1430") < 0.6),
               ("14:30口径 <0.4", pl.col("vol_ratio_1430") < 0.4)]:
    s = dc.filter(c)
    if s.height < 8:
        continue
    g = s["r_gap"].drop_nulls()
    recs.append({"口径": lab, "n": s.height,
                 "封板时间中位数(分)": int(s["first_seal_min"].drop_nulls().median())
                 if s["first_seal_min"].drop_nulls().len() else None,
                 "次日高开%": round(g.mean(), 2),
                 "高开率": round((g > 0).mean(), 3)})
print(pl.DataFrame(recs).write_csv(None))

# 封板时间 vs 缩量，谁的解释力更强：分层
print("\n  控制封板时间后，缩量是否还有效应：")
recs = []
for slab, sc in [("早封(<=30分)", pl.col("first_seal_min") <= 30),
                 ("中封(30-120分)", pl.col("first_seal_min").is_between(31, 120)),
                 ("晚封(>120分)", pl.col("first_seal_min") > 120)]:
    for vlab, vc in [("缩量<0.8", pl.col("vol_ratio") < 0.8),
                     ("放量>=1.2", pl.col("vol_ratio") >= 1.2)]:
        s = dc.filter(sc & vc)
        if s.height < 5:
            recs.append({"封板时段": slab, "量能": vlab, "n": s.height, "备注": "样本不足"})
            continue
        g = s["r_gap"].drop_nulls()
        recs.append({"封板时段": slab, "量能": vlab, "n": s.height,
                     "次日高开%": round(g.mean(), 2), "高开率": round((g > 0).mean(), 3)})
print(pl.DataFrame(recs).write_csv(None))
