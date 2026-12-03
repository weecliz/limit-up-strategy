# -*- coding: utf-8 -*-
"""验证 11-30 的评分在 12-01 的实际表现（样本外第一天）。"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import urllib.request

import polars as pl

sys.stdout.reconfigure(encoding="utf-8")


def q(code, mkt):
    u = f"http://qt.gtimg.cn/q={mkt}{code}"
    h = {"User-Agent": "Mozilla/5.0", "Referer": "https://gu.qq.com/"}
    r = urllib.request.urlopen(urllib.request.Request(u, headers=h), timeout=8)
    return r.read().decode("gbk", "ignore")


def mkt_of(sym):
    return "sh" if sym.endswith(".SH") else ("sz" if sym.endswith(".SZ") else "bj")


df = pl.read_csv("D:/TSP/打板/reports/20261130_limitup_scored.csv")
print(f"11-30 评分池: {df.height} 只")

# 分批取实时价
rows = []
syms = df["symbol"].to_list()
for i in range(0, len(syms), 40):
    batch = syms[i:i + 40]
    for sym in batch:
        code = sym.split(".")[0]
        try:
            t = q(code, mkt_of(sym))
            f = t.split("~")
            if len(f) < 40:
                continue
            rows.append({
                "symbol": sym,
                "now": float(f[3]), "prev": float(f[4]),
                "open": float(f[5]), "pct": float(f[32]),
                "high": float(f[33]), "low": float(f[34]),
                "turnover": float(f[38]) if f[38] else 0.0,
            })
        except Exception:
            continue

live = pl.DataFrame(rows)
merged = df.join(live, on="symbol", how="inner")
print(f"取到实时: {merged.height} 只")

# 次日收益：以昨日收盘（= 今日 prev）为买入价
merged = merged.with_columns([
    (pl.col("open") / pl.col("prev") - 1).mul(100).alias("r_open"),
    (pl.col("now") / pl.col("prev") - 1).mul(100).alias("r_now"),
])

print("\n" + "=" * 74)
print("1. 按 11-30 评分分组，12-01 的实际表现")
print("=" * 74)
m = merged.with_columns((pl.col("score").rank(descending=True) /
                         pl.len()).alias("pct"))
m = m.with_columns(
    pl.when(pl.col("pct") <= 0.2).then(pl.lit("TOP20%"))
    .when(pl.col("pct") <= 0.4).then(pl.lit("20-40%"))
    .when(pl.col("pct") <= 0.6).then(pl.lit("40-60%"))
    .when(pl.col("pct") <= 0.8).then(pl.lit("60-80%"))
    .otherwise(pl.lit("BOT20%")).alias("grp"))
print(m.group_by("grp").agg([
    pl.len().alias("n"),
    pl.col("r_open").mean().round(2).alias("次日开盘"),
    pl.col("r_now").mean().round(2).alias("现价收益"),
    (pl.col("r_now") > 0).mean().round(3).alias("红盘率"),
    (pl.col("pct") >= 9.8).mean().round(3).alias("涨停率"),
]).sort("grp", descending=True).write_csv(None))

# 秩相关
def sp(x, y):
    import numpy as np
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    import numpy as np
    return float(np.corrcoef(rx, ry)[0, 1])


import numpy as np
rho = sp(merged["score"].to_numpy(), merged["r_now"].to_numpy())
print(f"\n评分 vs 现价收益 秩相关: rho = {rho:+.3f}")

print("\n" + "=" * 74)
print("2. TOP 20 明细")
print("=" * 74)
print(m.filter(pl.col("grp") == "TOP20%")
      .sort("score", descending=True)
      .select(["symbol", "name", "score", "consecutive_limit_ups", "turnover_rate",
               "prev", "open", "now", "r_open", "r_now", "pct"])
      .to_pandas().to_string(index=False) if False else
      m.filter(pl.col("grp") == "TOP20%").sort("score", descending=True)
      .select(["symbol", "name", "score", "consecutive_limit_ups", "prev", "now",
               "r_open", "r_now", "pct"]).head(20).write_csv(None))

print("\n" + "=" * 74)
print("3. BOT 10 明细（对照组）")
print("=" * 74)
print(m.filter(pl.col("grp") == "BOT20%").sort("score")
      .select(["symbol", "name", "score", "consecutive_limit_ups", "prev", "now",
               "r_open", "r_now", "pct"]).head(10).write_csv(None))

from csv_zh import write_csv_zh
write_csv_zh(merged, "D:/TSP/打板/reports/20261201_score_check.csv")
