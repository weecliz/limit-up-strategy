# -*- coding: utf-8 -*-
"""龙头战法 · 第八步：定稿参数 + 卖出规则 + 容量。

已确认的事实（前七步）：
  1. 收益全部来自隔夜高开，T+1 开盘追买是负的 → 必须 T 日封板买入
  2. 「缩量」是最强单因子，且它 ≈ 「封板早」的可观测代理（中位 7 分钟 vs 237 分钟）
  3. 缩量在控制开盘位置后仍有独立效应，不是纯代理
  4. 8 年 × 6 环境 × 逐年全部一致，时间外推不衰减
  5. 龙头标签增量很小（+0.9pp），主要驱动是「板数 + 缩量 + 可买」

本步定稿：
  A. 卖出规则对比（次日开盘 / 次日收盘 / 涨停持有）
  B. 板数上限（找到收益开始衰减的位置）
  C. 最终规则的时间外推 + 分环境 + 容量
  D. 每日组合收益（等权，计入买不到的概率）
"""
import polars as pl
import numpy as np

DATA = "D:/TSP/data"
p = pl.read_parquet("D:/TSP/打板/reports/_leader_panel.parquet")

inst = pl.read_parquet(f"{DATA}/instruments/instruments.parquet").select(
    ["symbol", "name", "float_shares"])
p = p.join(inst, on="symbol", how="left")
lf = pl.scan_parquet(f"{DATA}/kline_daily_enriched/**/*.parquet", hive_partitioning=True)
amt = (lf.select(["symbol", "date", "amount", "open", "high", "low", "close",
                  "consecutive_limit_ups"]).collect()
       .with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
       .sort(["symbol", "date"])
       .with_columns(pl.col("amount").shift(1).over("symbol").alias("amt_prev")))
p = p.join(amt.select(["symbol", "date", "amt_prev"]), on=["symbol", "date"], how="left")
p = p.with_columns([
    pl.col("name").str.contains("ST").fill_null(False).alias("is_st"),
    (pl.col("amt_yi") * 1e8 / pl.col("amt_prev")).alias("vol_ratio"),
    ((pl.col("close") - pl.col("open")) / pl.col("close") * 100).alias("open_gap_pct"),
    ((pl.col("close") - pl.col("low")) / pl.col("close") * 100).alias("low_gap_pct"),
    pl.col("date").str.slice(0, 4).cast(pl.Int32).alias("yr"),
    # 持有到 T+1 收盘的总收益
    ((1 + pl.col("r_gap") / 100) * (1 + pl.col("r_d1") / 100) - 1).mul(100).alias("r_hold1"),
])

BASE = ((~pl.col("is_st")) & (~pl.col("yizi")) & (pl.col("amt_yi") >= 1.0)
        & (pl.col("symbol").str.starts_with("60") | pl.col("symbol").str.starts_with("00")
           | pl.col("symbol").str.starts_with("30")))
SHRINK = pl.col("vol_ratio") < 0.8
BUYABLE = (pl.col("open_gap_pct") >= 1.0) | (pl.col("low_gap_pct") >= 2.0)

print("=" * 100)
print("A. 卖出规则对比（缩量+可买，2-5板）")
print("=" * 100)
core = p.filter(BASE & SHRINK & BUYABLE & pl.col("consecutive_limit_ups").is_between(2, 5))
recs = [{"规则": "T+1开盘卖（打板标准）", "n": core.height,
         "收益%": round(core["r_gap"].mean(), 2),
         "胜率": round((core["r_gap"] > 0).mean(), 3),
         "5%分位%": round(float(np.percentile(core["r_gap"].drop_nulls().to_numpy(), 5)), 2)},
        {"规则": "T+1收盘卖", "n": core.height,
         "收益%": round(core["r_hold1"].mean(), 2),
         "胜率": round((core["r_hold1"] > 0).mean(), 3),
         "5%分位%": round(float(np.percentile(core["r_hold1"].drop_nulls().to_numpy(), 5)), 2)}]
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("B. 板数上限：缩量+可买，逐板数展开")
print("=" * 100)
recs = []
for b in range(1, 11):
    s = p.filter(BASE & SHRINK & BUYABLE & (pl.col("consecutive_limit_ups") == b))
    if s.height < 8:
        continue
    g = s["r_gap"].drop_nulls()
    recs.append({"板数": b, "n": s.height, "天数": s["date"].n_unique(),
                 "日均": round(s.height / s["date"].n_unique(), 2),
                 "次日高开%": round(g.mean(), 2),
                 "高开率": round((g > 0).mean(), 3),
                 "中位数%": round(g.median(), 2),
                 "5%分位%": round(float(np.percentile(g.to_numpy(), 5)), 2),
                 "亏超5%占比": round((g < -5).mean(), 3)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("C. 最终规则：2-5板 + 缩量(<0.8) + 可买 + 主板/创业板 + 非ST + 成交额>=1亿")
print("=" * 100)
FINAL = BASE & SHRINK & BUYABLE & pl.col("consecutive_limit_ups").is_between(2, 5)

recs = []
for seg, nm in [(pl.col("yr") <= 2021, "2019-2021"), (pl.col("yr").is_between(2022, 2023), "2022-2023"),
                (pl.col("yr") >= 2024, "2024-2026"), (pl.lit(True), "全样本")]:
    s = p.filter(FINAL & seg)
    g = s["r_gap"].drop_nulls()
    if g.len() == 0:
        continue
    recs.append({"区间": nm, "n": g.len(), "交易日": s["date"].n_unique(),
                 "日均选出": round(s.height / max(s["date"].n_unique(), 1), 2),
                 "次日高开%": round(g.mean(), 2),
                 "高开率": round((g > 0).mean(), 3),
                 "中位数%": round(g.median(), 2),
                 "5%分位%": round(float(np.percentile(g.to_numpy(), 5)), 2)})
print("时间外推:")
print(pl.DataFrame(recs).write_csv(None))

recs = []
for ph in sorted(p["phase"].drop_nulls().unique().to_list()):
    s = p.filter(FINAL & (pl.col("phase") == ph))
    if s.height < 5:
        recs.append({"环境": ph, "n": s.height, "次日高开%": None, "备注": "样本不足"})
        continue
    g = s["r_gap"].drop_nulls()
    recs.append({"环境": ph, "n": s.height, "天数": s["date"].n_unique(),
                 "次日高开%": round(g.mean(), 2),
                 "高开率": round((g > 0).mean(), 3),
                 "中位数%": round(g.median(), 2)})
print("\n分环境:")
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("D. 加「龙头」标签的增量（在最终规则之上）")
print("=" * 100)
recs = []
for lab, c in [("最终规则(不限龙头)", pl.lit(True)),
               ("+主线龙头(L2)", pl.col("tag") == "L2主线龙头"),
               ("+主线内最高板(L3)", pl.col("tag") == "L3主线内最高板"),
               ("非主线", (pl.col("tag") != "L2主线龙头") & (pl.col("tag") != "L3主线内最高板"))]:
    s = p.filter(FINAL & c)
    if s.height < 8:
        continue
    g = s["r_gap"].drop_nulls()
    recs.append({"口径": lab, "n": s.height, "天数": s["date"].n_unique(),
                 "日均": round(s.height / s["date"].n_unique(), 2),
                 "次日高开%": round(g.mean(), 2),
                 "高开率": round((g > 0).mean(), 3),
                 "中位数%": round(g.median(), 2),
                 "5%分位%": round(float(np.percentile(g.to_numpy(), 5)), 2)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("E. 每日组合（等权，只算有信号的交易日）")
print("=" * 100)
for nm, c in [("最终规则", FINAL),
              ("最终规则+主线", FINAL & (pl.col("tag").is_in(["L2主线龙头", "L3主线内最高板"]))),
              ("仅2板(打1进2)", BASE & SHRINK & BUYABLE & (pl.col("consecutive_limit_ups") == 2)),
              ("仅3板(打2进3)", BASE & SHRINK & BUYABLE & (pl.col("consecutive_limit_ups") == 3))]:
    s = p.filter(c & pl.col("r_gap").is_not_null())
    if s.height == 0:
        continue
    daily = []
    for dt, g in s.group_by("date", maintain_order=True):
        daily.append(g["r_gap"].mean() / 100.0)
    r = np.array(daily)
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(eq)
    # 折算：一年 244 交易日里有多少天有信号
    n_all_days = p["date"].n_unique()
    freq = len(r) / n_all_days
    print(f"  {nm}: 有信号 {len(r)}/{n_all_days} 天 ({freq*100:.1f}%)  "
          f"日均单笔 {r.mean()*100:+.2f}%  日胜率 {(r>0).mean():.1%}  "
          f"最大回撤 {((eq/peak)-1).min()*100:.1f}%  "
          f"累计(仅信号日) {(eq[-1]-1)*100:+.1f}%")

print("\n" + "=" * 100)
print("F. 单笔盈亏分布（最终规则）")
print("=" * 100)
g = p.filter(FINAL)["r_gap"].drop_nulls().to_numpy()
for lo, hi in [(-100, -10), (-10, -5), (-5, -2), (-2, 0), (0, 2), (2, 5), (5, 10), (10, 100)]:
    k = ((g >= lo) & (g < hi)).mean()
    print(f"  [{lo:>4}%, {hi:>4}%): {k*100:5.1f}%")
print(f"  均值 {g.mean():+.2f}%  中位数 {np.median(g):+.2f}%  "
      f"标准差 {g.std():.2f}%  最差 {g.min():.1f}%  最好 {g.max():.1f}%")
