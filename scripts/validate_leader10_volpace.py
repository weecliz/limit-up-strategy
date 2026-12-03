# -*- coding: utf-8 -*-
"""龙头战法 · 第十步：用「买入时刻可知」的指标预测封板成败。

第九步的结论：按「首次触及涨停价就买」，真实期望是 -0.72%（早封）到 +1.00%（晚封），
盈亏全靠「这笔买完之后封不封得住」这个不可知事件。这是策略能否成立的分水岭。

本步只用一个实盘买得到的信息做预测：
    封板那一刻，累计成交额 / (前日全天成交额 × 已过交易时间占比)
  = 「缩量快封」程度，值越小说明越少的量就把板封上了，封得越硬。

不用全天成交额（那是未来的数据）。只用触板时刻之前的累计量。
然后检验它在「触板即买」口径下，能否把失败率显著分开。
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
print(f"全市场分钟覆盖: {len(full)} 天")

inst = pl.read_parquet(f"{DATA}/instruments/instruments.parquet").select(["symbol", "name"])
lf = pl.scan_parquet(f"{DATA}/kline_daily_enriched/**/*.parquet", hive_partitioning=True)
allk = (lf.select(["symbol", "date", "open", "high", "low", "close", "amount",
                   "turnover_rate"]).collect()
        .with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
        .filter(~pl.col("symbol").str.ends_with(".BJ"))
        .sort(["symbol", "date"]))
allk = allk.with_columns([
    pl.col("close").shift(1).over("symbol").alias("prev_close"),
    pl.col("amount").shift(1).over("symbol").alias("amt_prev"),
    pl.col("open").shift(-1).over("symbol").alias("n_open"),
])
allk = allk.join(inst, on="symbol", how="left")

rows = []
for dt in full:
    day = allk.filter((pl.col("date") == dt) & pl.col("prev_close").is_not_null()
                      & pl.col("n_open").is_not_null() & (pl.col("amount") >= 1e8)
                      & pl.col("amt_prev").is_not_null()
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
                      "prev_close", "n_open", "amt_prev", "amount", "turnover_rate"])
    m = m.join(lim, on="symbol", how="inner")
    m = m.with_columns((pl.col("high") >= pl.col("lu_price") - 0.011).alias("touch"))

    for g in m.partition_by("symbol", maintain_order=True):
        tl = g["touch"].to_list()
        if not any(tl):
            continue
        fi = next(j for j, t in enumerate(tl) if t)
        r = g.row(0, named=True)
        # 触板时刻的累计成交额（只用触板前的数据，实盘可得）
        cum_amt = float(g["amount"][:fi + 1].sum() or 0)
        # A股连续竞价 240 分钟，触板时已过的比例
        elapsed = max((fi + 1) / 240.0, 0.01)
        buy = float(r["lu_price"])
        rows.append({
            "date": dt, "symbol": r["symbol"],
            "first_touch_min": fi + 1,
            "sealed": bool(float(r["d_close"]) >= buy - 0.011),
            "ret": (float(r["n_open"]) / buy - 1) * 100,
            "close_vs_buy": (float(r["d_close"]) / buy - 1) * 100,
            # 核心指标：触板时量能进度（<1 = 用比昨天同期更少的量封住了）
            "vol_pace": cum_amt / (float(r["amt_prev"]) * elapsed) if r["amt_prev"] else None,
            "cum_amt_yi": round(cum_amt / 1e8, 2),
            "amt_prev_yi": round(float(r["amt_prev"]) / 1e8, 2),
            "turnover_rate": r["turnover_rate"],
        })

d = pl.DataFrame(rows).filter(pl.col("vol_pace").is_not_null())
print(f"样本: {d.height} 条 / {d['date'].n_unique()} 天")
print(f"整体封板成功率: {d['sealed'].mean():.1%}")

print("\n" + "=" * 100)
print("1. 触板时量能进度(vol_pace) 分档：能否提前预测封板成败")
print("=" * 100)
d = d.with_columns(
    pl.when(pl.col("vol_pace") < 0.3).then(pl.lit("1 极缩量<0.3"))
    .when(pl.col("vol_pace") < 0.6).then(pl.lit("2 缩量0.3-0.6"))
    .when(pl.col("vol_pace") < 1.0).then(pl.lit("3 平量0.6-1.0"))
    .when(pl.col("vol_pace") < 2.0).then(pl.lit("4 放量1.0-2.0"))
    .otherwise(pl.lit("5 巨量>2.0")).alias("vp"))
recs = []
for k in sorted(d["vp"].unique().to_list()):
    s = d.filter(pl.col("vp") == k)
    if s.height < 5:
        continue
    recs.append({"量能进度": k, "n": s.height,
                 "封板成功率": round(s["sealed"].mean(), 3),
                 "封住组隔夜%": round(s.filter(pl.col("sealed"))["ret"].mean(), 2)
                 if s.filter(pl.col("sealed")).height else None,
                 "未封组隔夜%": round(s.filter(~pl.col("sealed"))["ret"].mean(), 2)
                 if s.filter(~pl.col("sealed")).height else None,
                 "全组真实期望%": round(s["ret"].mean(), 2)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("2. 量能进度 × 触板时间，交叉看成功率")
print("=" * 100)
d = d.with_columns(
    pl.when(pl.col("first_touch_min") <= 30).then(pl.lit("早"))
    .when(pl.col("first_touch_min") <= 120).then(pl.lit("中"))
    .otherwise(pl.lit("晚")).alias("tb"))
recs = []
for tb in ["早", "中", "晚"]:
    for vlab, vc in [("缩量<0.6", pl.col("vol_pace") < 0.6),
                     ("放量>=1.0", pl.col("vol_pace") >= 1.0)]:
        s = d.filter((pl.col("tb") == tb) & vc)
        if s.height < 5:
            continue
        recs.append({"触板时间": tb, "量能进度": vlab, "n": s.height,
                     "封板成功率": round(s["sealed"].mean(), 3),
                     "真实期望%": round(s["ret"].mean(), 2)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("3. 只做「缩量快封」：成功率与真实期望")
print("=" * 100)
recs = []
for vlab, vc in [("vol_pace<0.3", pl.col("vol_pace") < 0.3),
                 ("vol_pace<0.6", pl.col("vol_pace") < 0.6),
                 ("vol_pace<1.0", pl.col("vol_pace") < 1.0),
                 ("全部（触板即买）", pl.lit(True))]:
    s = d.filter(vc)
    if s.height < 5:
        continue
    recs.append({"条件": vlab, "n": s.height, "封板成功率": round(s["sealed"].mean(), 3),
                 "真实期望%": round(s["ret"].mean(), 2),
                 "中位数%": round(s["ret"].median(), 2),
                 "5%分位%": round(float(np.percentile(s["ret"].to_numpy(), 5)), 2),
                 "亏超5%占比": round((s["ret"] < -5).mean(), 3)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("4. 逐日：若只用「vol_pace<0.6 则触板即买」，每天结果")
print("=" * 100)
sel = d.filter(pl.col("vol_pace") < 0.6)
recs = []
for dt, g in sel.group_by("date", maintain_order=True):
    recs.append({"日期": str(dt), "笔数": int(g.height),
                 "成功率": round(float(g["sealed"].mean()), 2),
                 "当日平均%": round(float(g["ret"].mean()), 2)})
print(pl.DataFrame(recs).write_csv(None))
