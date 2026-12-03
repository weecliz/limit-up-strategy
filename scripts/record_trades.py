# -*- coding: utf-8 -*-
"""交易记录：12-01 操作结算与复盘。

数据源：用户实际成交价；收盘价核对用腾讯行情（本地 TSP 12-01 分区为 13:47 盘中快照，不做收盘依据）。
"""
import os
import sys

import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csv_zh import write_csv_zh

# (标的, 代码, 成本, 卖出价, 手数, 买入日, 卖出日, 卖出理由)
TRADES = [
    ("华胜天成", "600410.SH", 19.862, 24.11, 2, "2026-11-26/27", "2026-12-01",
     "换手43.92%灭顶级天量，冲板两次未封，尾盘回落"),
    ("拓维信息", "002261.SZ", 23.06, 29.13, 1, "2026-11-27", "2026-12-01",
     "冲高卖出，落袋4板一字利润"),
    ("云鼎科技", "000409.SZ", 9.73, 8.97, 1, "2026-12-01", "2026-12-02",
     "T+1次日卖出，开盘即最高价的假一字"),
    ("沈阳机床", "000410.SZ", 7.45, 6.67, 1, "2026-12-01", "2026-12-02",
     "T+1次日卖出，冲高回落破位"),
]

rows = []
for name, code, cost, px, sh, bd, sd, reason in TRADES:
    pct = (px / cost - 1) * 100
    rows.append({
        "标的": name, "代码": code, "买入日": bd, "卖出日": sd,
        "成本价": round(cost, 3), "卖出价": round(px, 2), "手数": sh,
        "盈亏%": round(pct, 2),
        "盈亏元": round((px - cost) * 100 * sh, 0),
        "持有天数": (1 if bd == sd else 2),
        "卖出理由": reason,
    })

df = pl.DataFrame(rows)
total = df["盈亏元"].sum()
win = df.filter(pl.col("盈亏%") > 0).height
print(f"{'标的':<10}{'成本':>8}{'卖出':>8}{'手':>4}{'盈亏%':>9}{'盈亏元':>9}")
print("-" * 52)
for r in rows:
    print(f"{r['标的']:<10}{r['成本价']:>8.2f}{r['卖出价']:>8.2f}{r['手数']:>4}"
          f"{r['盈亏%']:>+8.2f}%{r['盈亏元']:>+9.0f}")
print("-" * 52)
print(f"{'合计':<10}{'':>8}{'':>8}{'':>4}{'':>9}{total:>+9.0f}")
print(f"\n胜率: {win}/{len(rows)} = {win/len(rows)*100:.0f}%")

# 写入交易记录
os.makedirs("D:/TSP/打板/trades", exist_ok=True)
write_csv_zh(df, "D:/TSP/打板/trades/20261201_交易结算.csv")
print("\n已保存 trades/20261201_交易结算.csv")
