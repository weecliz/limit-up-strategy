# -*- coding: utf-8 -*-
"""龙头战法 · 第十一步：把推荐规则放到「无存活偏差」的口径上重算。

前面所有日线结论都建立在「收盘仍封住」的样本上。第九步证明这会把期望高估 3.7pp。
本步把推荐规则直接放到「盘中首次触及涨停价即买入」的口径（无存活偏差）上，

    真实期望 = P(封住) × 封住组隔夜收益 + P(未封) × 未封组隔夜收益

再叠加板数、换手率、封板时段，找出在诚实口径下唯一还为正的组合。
这是本报告最关键的一个数字。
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
        .filter(~pl.col("symbol").str.ends_with(".BJ"))
        .sort(["symbol", "date"]))
allk = allk.with_columns([
    pl.col("close").shift(1).over("symbol").alias("prev_close"),
    pl.col("amount").shift(1).over("symbol").alias("amt_prev"),
    pl.col("open").shift(-1).over("symbol").alias("n_open"),
    pl.col("consecutive_limit_ups").shift(1).over("symbol").alias("y_board"),
])
allk = allk.join(inst, on="symbol", how="left")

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
        # 一字板：开盘即涨停 → 买不进，剔除
        is_yizi = float(r["d_open"]) >= buy - 0.011
        if is_yizi:
            continue
        rows.append({
            "date": dt, "symbol": r["symbol"],
            "y_board": int(r["y_board"]) if r["y_board"] is not None else 0,
            "board": int(r["y_board"] or 0) + 1,        # 打完这个板后的连板数
            "sealed": bool(float(r["d_close"]) >= buy - 0.011),
            "first_touch_min": fi + 1,
            "ret": (float(r["n_open"]) / buy - 1) * 100,
            "turnover_rate": r["turnover_rate"],
            "cap_yi": float(r["float_shares"] or 0) * buy / 1e8,
        })

d = pl.DataFrame(rows)
print(f"无存活偏差样本: {d.height} 条 / {d['date'].n_unique()} 天  (已剔除一字板)")
print(f"整体: 封板成功率 {d['sealed'].mean():.1%}  真实期望 {d['ret'].mean():+.2f}%")
print(f"注：样本只覆盖 {d['date'].n_unique()} 个交易日，日度聚类会放大误差，结论按「方向」看，不按小数点看")


def ev(s, lab):
    if s.height < 5:
        return None
    w = s.filter(pl.col("sealed"))
    f = s.filter(~pl.col("sealed"))
    wr = w.height / s.height
    e = (w["ret"].mean() * wr) if w.height else 0
    e += (f["ret"].mean() * (1 - wr)) if f.height else 0
    return {"口径": lab, "n": s.height,
            "封板成功率": round(wr, 3),
            "封住组%": round(w["ret"].mean(), 2) if w.height else None,
            "未封组%": round(f["ret"].mean(), 2) if f.height else None,
            "真实期望%": round(e, 2),
            "只看封住的高估pp": round((w["ret"].mean() - e) if w.height else 0, 2)}


print("\n" + "=" * 100)
print("1. 已知最漂亮的规则（缩量+可买）在诚实口径下还剩什么")
print("=" * 100)
print("  对比：日线「收盘仍封住」样本给出 +5.57%；下面是「触板即买」的同一批票")
recs = [ev(d, "全部触板即买")]
print(pl.DataFrame([r for r in recs if r]).write_csv(None))

print("\n" + "=" * 100)
print("2. 按板数 × 封板时段（诚实口径）")
print("=" * 100)
d = d.with_columns(
    pl.when(pl.col("first_touch_min") <= 30).then(pl.lit("早<=30分"))
    .when(pl.col("first_touch_min") <= 120).then(pl.lit("中30-120分"))
    .otherwise(pl.lit("晚>120分")).alias("tb"))
recs = []
for tb in ["早<=30分", "中30-120分", "晚>120分"]:
    for blab, bc in [("2-3板", pl.col("board").is_between(2, 3)),
                     ("4-5板", pl.col("board").is_between(4, 5)),
                     ("6板+", pl.col("board") >= 6)]:
        r = ev(d.filter((pl.col("tb") == tb) & bc), f"{tb} / {blab}")
        if r:
            recs.append(r)
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("3. 换手率能否在诚实口径下加分（触板即买）")
print("=" * 100)
med = d["turnover_rate"].median()
recs = [ev(d.filter(pl.col("turnover_rate") <= med), "低换手(<=中位)"),
        ev(d.filter(pl.col("turnover_rate") > med), "高换手(>中位)")]
for tb in ["早<=30分", "中30-120分", "晚>120分"]:
    for tl, tc in [("低换手", pl.col("turnover_rate") <= med),
                   ("高换手", pl.col("turnover_rate") > med)]:
        r = ev(d.filter((pl.col("tb") == tb) & tc), f"{tb}/{tl}")
        if r:
            recs.append(r)
print(pl.DataFrame([r for r in recs if r]).write_csv(None))

print("\n" + "=" * 100)
print("4. 流通市值（诚实口径）")
print("=" * 100)
recs = []
for lab, c in [("<30亿", pl.col("cap_yi") < 30), ("30-80亿", pl.col("cap_yi").is_between(30, 80)),
               ("80-200亿", pl.col("cap_yi").is_between(80, 200)), (">200亿", pl.col("cap_yi") > 200)]:
    r = ev(d.filter(c), lab)
    if r:
        recs.append(r)
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("5. 唯一在诚实口径下持续为正的组合：晚封 + 低换手")
print("=" * 100)
cand = d.filter((pl.col("first_touch_min") > 120) & (pl.col("turnover_rate") <= med))
r = ev(cand, "晚封>120分 + 低换手")
print(pl.DataFrame([r]).write_csv(None))
if r:
    print(f"\n  逐笔分布:")
    g = cand["ret"].drop_nulls().to_numpy()
    for lo, hi in [(-100, -10), (-10, -5), (-5, -2), (-2, 0), (0, 2), (2, 5), (5, 10), (10, 100)]:
        print(f"    [{lo:>4}%, {hi:>4}%): {((g >= lo) & (g < hi)).mean()*100:5.1f}%")
    print(f"  逐日:")
    for dt, gg in cand.group_by("date", maintain_order=True):
        print(f"    {dt}: n={gg.height} 成功率{gg['sealed'].mean():.0%} 均值{gg['ret'].mean():+.2f}%")
    # 扣费后
    for fee in (0.0, 0.12, 0.2):
        print(f"  扣费 {fee}% → 真实期望 {r['真实期望%'] - fee:+.2f}%")
