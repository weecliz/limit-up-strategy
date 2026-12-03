# -*- coding: utf-8 -*-
"""龙头战法 · 第九步：量化「封板失败」的存活偏差（最关键的证伪检验）。

问题：
  面板每一行都是「T 日收盘仍封在涨停」的票。但实盘是盘中封板那一刻买入，
  买完之后还有可能炸板、收盘跌到涨停下方。这些「买了但没封住」的交易
  在第一~八步里被完全排除了，等于假设「我每次都只在最终封住的票上下单」——
  这是不可能做到的，是典型的存活偏差。

本步用 13 个全市场分钟交易日（2026-11-16 ~ 12-02）量化：
  1. 盘中触及涨停的票里，多少比例收盘没封住（封板失败率）
  2. 失败的那批，以「首次触及涨停价」买入、次日开盘卖出，亏多少
  3. 把失败样本按同样的比例混进盈利样本，重算真实期望

这是把「漂亮的 +5.57%」拉回地面的检验。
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
print(f"全市场分钟覆盖: {len(full)} 天  {full[0]} ~ {full[-1]}")

inst = pl.read_parquet(f"{DATA}/instruments/instruments.parquet").select(["symbol", "name"])
lf = pl.scan_parquet(f"{DATA}/kline_daily_enriched/**/*.parquet", hive_partitioning=True)
allk = (lf.select(["symbol", "date", "open", "high", "low", "close", "amount",
                   "consecutive_limit_ups"]).collect()
        .with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
        .filter(~pl.col("symbol").str.ends_with(".BJ"))
        .sort(["symbol", "date"]))
allk = allk.with_columns([
    pl.col("close").shift(1).over("symbol").alias("prev_close"),
    pl.col("open").shift(-1).over("symbol").alias("n_open"),
])
allk = allk.join(inst, on="symbol", how="left")

rows = []
for dt in full:
    day = allk.filter(pl.col("date") == dt).filter(
        pl.col("prev_close").is_not_null() & pl.col("n_open").is_not_null()
        & (pl.col("amount") >= 1e8)
        & ~pl.col("name").str.contains("ST").fill_null(False))
    if day.height == 0:
        continue
    m = pl.read_parquet(f"{DATA}/kline_minute/date={dt}/part.parquet")
    m = m.filter(pl.col("symbol").is_in(day["symbol"].to_list()))
    mins = (pl.col("datetime").dt.hour().cast(pl.Int32) * 60
            + pl.col("datetime").dt.minute().cast(pl.Int32))
    m = m.filter(mins.is_between(571, 900)).sort(["symbol", "datetime"])
    if m.height == 0:
        continue
    # 涨停价：主板 10%，创业板/科创 20%（四舍五入到分）
    day = day.with_columns(
        pl.when(pl.col("symbol").str.starts_with("30") | pl.col("symbol").str.starts_with("68"))
        .then(pl.col("prev_close") * 1.20).otherwise(pl.col("prev_close") * 1.10)
        .round(2).alias("lu_price"))
    # 分钟帧本身有 close/high/low，日线列必须改名后再 join，否则会静默取到分钟列
    lim = day.select([
        "symbol", "lu_price",
        pl.col("close").alias("d_close"),
        pl.col("open").alias("d_open"),
        pl.col("high").alias("d_high"),
        pl.col("low").alias("d_low"),
        "prev_close", "n_open", "consecutive_limit_ups", "amount"])
    m = m.join(lim, on="symbol", how="inner")
    # 盘中是否触及涨停价（分钟 high 触到涨停价）
    m = m.with_columns((pl.col("high") >= pl.col("lu_price") - 0.011).alias("touch"))

    for g in m.partition_by("symbol", maintain_order=True):
        if not g["touch"].any():
            continue
        touch = g["touch"].to_list()
        fi = next((j for j, t in enumerate(touch) if t), None)
        if fi is None:
            continue
        r = g.row(0, named=True)
        buy = float(r["lu_price"])
        # 用全天最高价复核：是否真的触及过涨停（防止分钟缺bar导致漏判）
        touched = bool(r["d_high"] >= buy - 0.011)
        rows.append({
            "date": dt, "symbol": r["symbol"],
            "board": int(r["consecutive_limit_ups"]),
            # 日线收盘价 = 涨停价 → 当日最终封住
            "closed_sealed": bool(float(r["d_close"]) >= buy - 0.011),
            "touched_daily": touched,
            "first_touch_min": fi + 1,
            "buy_px": buy,
            "n_open": float(r["n_open"]),
            "ret": (float(r["n_open"]) / buy - 1) * 100,
            # 若当日买入后炸板，收盘浮亏多少（衡量当天的心态压力，不参与收益计算）
            "close_vs_buy": (float(r["d_close"]) / buy - 1) * 100,
        })

d = pl.DataFrame(rows)
print(f"\n盘中触及涨停样本: {d.height} 条 / {d['date'].n_unique()} 天")

print("\n" + "=" * 100)
print("1. 封板失败率（盘中触及涨停 → 收盘没封住）")
print("=" * 100)
tot = d.height
fail = d.filter(~pl.col("closed_sealed"))
print(f"  触及涨停总数: {tot}")
print(f"  收盘仍封住:   {d.filter(pl.col('closed_sealed')).height}  "
      f"({d.filter(pl.col('closed_sealed')).height/tot*100:.1f}%)")
print(f"  收盘未封住:   {fail.height}  ({fail.height/tot*100:.1f}%)  ← 这就是存活偏差的规模")
print(f"\n  按板数:")
recs = []
for b in range(1, 8):
    s = d.filter(pl.col("board") == b)
    if s.height < 5:
        continue
    recs.append({"前收盘连板数": b, "触及涨停": s.height,
                 "封住": s.filter(pl.col("closed_sealed")).height,
                 "封板失败率": round(1 - s.filter(pl.col("closed_sealed")).height / s.height, 3)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("2. 封板失败那批，买入后亏多少（这才是实盘的隐藏成本）")
print("=" * 100)
print(f"  封住组   隔夜收益: {d.filter(pl.col('closed_sealed'))['ret'].mean():+.2f}%  "
      f"(n={d.filter(pl.col('closed_sealed')).height})")
print(f"  未封住组 隔夜收益: {fail['ret'].mean():+.2f}%  (n={fail.height})")
print(f"  未封住组 当日收盘浮亏: {fail['close_vs_buy'].mean():+.2f}%  "
      f"(中位 {fail['close_vs_buy'].median():+.2f}%)")

print("\n" + "=" * 100)
print("3. 按「首次触及涨停的时间」分档：早触及的失败率与收益")
print("=" * 100)
d2 = d.with_columns(
    pl.when(pl.col("first_touch_min") <= 30).then(pl.lit("早(<=30分)"))
    .when(pl.col("first_touch_min") <= 120).then(pl.lit("中(30-120分)"))
    .otherwise(pl.lit("晚(>120分)")).alias("tb"))
recs = []
for tb in ["早(<=30分)", "中(30-120分)", "晚(>120分)"]:
    s = d2.filter(pl.col("tb") == tb)
    if s.height == 0:
        continue
    w = s.filter(pl.col("closed_sealed"))
    f = s.filter(~pl.col("closed_sealed"))
    recs.append({"触及时段": tb, "n": s.height,
                 "封板失败率": round(1 - w.height / s.height, 3),
                 "封住组隔夜%": round(w["ret"].mean(), 2) if w.height else None,
                 "未封组隔夜%": round(f["ret"].mean(), 2) if f.height else None,
                 "全组隔夜%": round(s["ret"].mean(), 2)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("4. 真实期望 = 封住组 × (1-失败率) + 未封组 × 失败率")
print("=" * 100)
for tb in ["早(<=30分)", "中(30-120分)", "晚(>120分)"]:
    s = d2.filter(pl.col("tb") == tb)
    if s.height < 10:
        continue
    w = s.filter(pl.col("closed_sealed"))
    f = s.filter(~pl.col("closed_sealed"))
    if w.height == 0 or f.height == 0:
        continue
    wr = w.height / s.height
    true_exp = w["ret"].mean() * wr + f["ret"].mean() * (1 - wr)
    print(f"  {tb}: 封住率 {wr:.1%}  封住 {w['ret'].mean():+.2f}%  未封 {f['ret'].mean():+.2f}%  "
          f"→ 真实期望 {true_exp:+.2f}%   (若只看封住组会高估 {(w['ret'].mean()-true_exp):+.2f}pp)")

print("\n" + "=" * 100)
print("5. 与前面「缩量」结论合起来看：缩量涨停的失败率是否更低")
print("=" * 100)
amt = (allk.select(["symbol", "date", "amount"]).sort(["symbol", "date"])
       .with_columns(pl.col("amount").shift(1).over("symbol").alias("amt_prev")))
d3 = d.join(amt.select(["symbol", "date", "amt_prev"]), on=["symbol", "date"], how="left")
d3 = d3.with_columns((pl.col("buy_px") * 0).alias("_"))
day_amt = (allk.select(["symbol", "date", "close", "prev_close", "amount"]))
d3 = d3.join(day_amt, on=["symbol", "date"], how="left")
d3 = d3.with_columns((pl.col("amount") / pl.col("amt_prev")).alias("vol_ratio"))
recs = []
for vlab, vc in [("缩量<0.8", pl.col("vol_ratio") < 0.8),
                 ("平量0.8-1.2", pl.col("vol_ratio").is_between(0.8, 1.2)),
                 ("放量>1.2", pl.col("vol_ratio") > 1.2)]:
    s = d3.filter(vc)
    if s.height < 10:
        continue
    w = s.filter(pl.col("closed_sealed"))
    f = s.filter(~pl.col("closed_sealed"))
    wr = w.height / s.height
    exp = (w["ret"].mean() * wr + f["ret"].mean() * (1 - wr)) if f.height else w["ret"].mean()
    recs.append({"量能": vlab, "n": s.height, "封板失败率": round(1 - wr, 3),
                 "封住组隔夜%": round(w["ret"].mean(), 2),
                 "未封组隔夜%": round(f["ret"].mean(), 2) if f.height else None,
                 "真实期望%": round(exp, 2)})
print(pl.DataFrame(recs).write_csv(None))
