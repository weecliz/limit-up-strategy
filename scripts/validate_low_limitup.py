# -*- coding: utf-8 -*-
"""验证：冰点次日是否真的不该打板 + 涨停家数阈值是否有效。

用户判断（12-01复盘）：
  1. 涨停65家是冰点，次日打板胜率最差
  2. 涨停家数回升到100家以上才该恢复打板
  3. 华胜43.92%换手是「灭顶级天量」，属出货完成

用 1694 天日线全样本验证这三条。
"""
import os
import sys

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csv_zh import write_csv_zh

DATA = "D:/TSP/data"
DAYS = sorted(x.split("=")[1] for x in os.listdir(f"{DATA}/kline_daily_enriched")
              if x.startswith("date="))

CACHE = {}
def load(dt, cols=None):
    key = (dt, tuple(cols) if cols else None)
    if key not in CACHE:
        CACHE[key] = pl.read_parquet(
            f"{DATA}/kline_daily_enriched/date={dt}/part.parquet",
            columns=cols)
        if len(CACHE) > 12:
            for kk in list(CACHE)[:4]:
                del CACHE[kk]
    return CACHE[key]


# ========== 逐日统计涨停数 + 次日涨停股表现 ==========
rows = []
for i in range(len(DAYS) - 1):
    t, n = DAYS[i], DAYS[i + 1]
    a = load(t, ["symbol", "close", "consecutive_limit_ups", "turnover_rate"])
    a = a.filter(~pl.col("symbol").str.ends_with(".BJ"))
    lu_today = a.filter(pl.col("consecutive_limit_ups") >= 1)
    n_today = lu_today.height
    if n_today < 5:
        continue

    b = load(n, ["symbol", "open", "close", "high", "consecutive_limit_ups"])
    b = b.filter(~pl.col("symbol").str.ends_with(".BJ"))
    n_tomorrow = b.filter(pl.col("consecutive_limit_ups") >= 1).height

    # 次日：当天涨停股的表现（打板买入=今日收盘价，次日开盘/收盘卖出）
    m = (lu_today.select(["symbol", "close", "consecutive_limit_ups"])
         .join(b.select(["symbol", pl.col("open").alias("o2"),
                         pl.col("close").alias("c2"),
                         pl.col("consecutive_limit_ups").alias("lu2")]),
               on="symbol", how="inner"))
    if m.height < 5:
        continue
    m = m.with_columns([
        (pl.col("o2") / pl.col("close") - 1).mul(100).alias("r_open"),
        (pl.col("c2") / pl.col("close") - 1).mul(100).alias("r_close"),
        (pl.col("lu2") >= 2).alias("lianban"),
    ])
    rows.append({
        "date": t, "n_today": n_today, "n_tomorrow": n_tomorrow,
        "avg_r_open": m["r_open"].mean(),
        "avg_r_close": m["r_close"].mean(),
        "open_win": (m["r_open"] > 0).mean(),
        "lianban_rate": m["lianban"].mean(),
        "sample": m.height,
    })

df = pl.DataFrame(rows)
print(f"有效交易日: {df.height}\n")

# ---------- 按当日涨停数分档 ----------
df = df.with_columns(
    pl.when(pl.col("n_today") < 40).then(pl.lit("A <40 冰点"))
    .when(pl.col("n_today") < 70).then(pl.lit("B 40-70 低谷"))
    .when(pl.col("n_today") < 100).then(pl.lit("C 70-100 偏弱"))
    .when(pl.col("n_today") < 150).then(pl.lit("D 100-150 中性"))
    .when(pl.col("n_today") < 250).then(pl.lit("E 150-250 活跃"))
    .otherwise(pl.lit("F >250 亢奋")).alias("档位"))

print("=" * 80)
print("核心验证：当日涨停家数 → 次日打板（今收盘买、次日卖）的实际结果")
print("=" * 80)
res = df.group_by("档位").agg([
    pl.len().alias("天数"),
    pl.col("n_today").mean().round(0).alias("平均涨停数"),
    pl.col("avg_r_open").mean().round(2).alias("次日开盘%"),
    pl.col("avg_r_close").mean().round(2).alias("次日收盘%"),
    pl.col("open_win").mean().round(3).alias("高开概率"),
    pl.col("lianban_rate").mean().round(3).alias("晋级连板率"),
    pl.col("n_tomorrow").mean().round(0).alias("次日涨停数"),
]).sort("档位")
print(res.write_csv(None))

# ---------- 阈值检验：100家 ----------
print("=" * 80)
print("阈值检验：涨停家数 >100 时 vs <100 时的次日打板结果")
print("=" * 80)
for lo, hi, label in [(0, 40, "冰点(<40)"), (40, 70, "低谷(40-70)"),
                      (70, 100, "偏弱(70-100)"), (100, 150, "中性(100-150)"),
                      (150, 250, "活跃(150-250)"), (250, 9999, "亢奋(>250)")]:
    s = df.filter(pl.col("n_today").is_between(lo, hi))
    if s.height < 5:
        continue
    print(f"{label:<16} 天数={s.height:4d}  次日开盘={s['avg_r_open'].mean():+6.2f}%  "
          f"高开率={s['open_win'].mean()*100:5.1f}%  连板晋级率={s['lianban_rate'].mean()*100:5.1f}%")

# ---------- 65家附近的表现 ----------
print("\n" + "=" * 80)
print("聚焦：涨停 50~85 家（对应今天的 65 家）")
print("=" * 80)
s = df.filter(pl.col("n_today").is_between(50, 85))
print(f"历史出现 {s.height} 次")
print(f"  次日平均开盘: {s['avg_r_open'].mean():+.2f}%   中位 {s['avg_r_open'].median():+.2f}%")
print(f"  次日平均收盘: {s['avg_r_close'].mean():+.2f}%   中位 {s['avg_r_close'].median():+.2f}%")
print(f"  高开概率: {s['open_win'].mean()*100:.1f}%")
print(f"  连板晋级率: {s['lianban_rate'].mean()*100:.1f}%")
print(f"  次日涨停数均值: {s['n_tomorrow'].mean():.0f}")

# ---------- 今日涨停股次日表现的分布（风险） ----------
print("\n" + "=" * 80)
print("注：以上为「涨停池平均」，不代表每只都会亏")
print("=" * 80)

write_csv_zh(res, "D:/TSP/打板/reports/20261201_涨停家数阈值验证.csv")
print("\n已保存 reports/20261201_涨停家数阈值验证.csv")
