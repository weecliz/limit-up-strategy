"""估算 baostock 5 分钟数据抓取规模：按需抓「涨停日 + 其后 10 个交易日」。"""
import os
import sys

import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import data_loader as dl
from limitup import labels as lb

d = lb.add_forward_fields(dl.load_daily(None))
d = d.filter(pl.col("date") >= pl.lit("2020-01-01").str.to_date())
pool = d.filter(pl.col("is_sealed"))
syms = pool["symbol"].unique().to_list()
print("封板样本", pool.height, "股票", len(syms), "交易日", pool["date"].n_unique())

# 每只票需要抓的日期：封板日 + 之后 10 个交易日（MAX_HOLD=10 的持有窗口）
cal = sorted(d["date"].unique().to_list())
idx = {c: i for i, c in enumerate(cal)}
need = {}
for sym, dt_ in zip(pool["symbol"].to_list(), pool["date"].to_list()):
    i = idx[dt_]
    need.setdefault(sym, set()).update(cal[i:i + 11])

total_pairs = sum(len(v) for v in need.values())
print("(股票, 日期) 对数", total_pairs)
print("若一次请求抓一段连续区间：")
print("  单票平均天数", round(total_pairs / len(need), 1))
# 请求数上界 = 股票数（一票一次连续区间）或 股票数×分段
print("  最少请求数 =", len(need), "（每票一次连续区间，但区间可能横跨多年）")
print("  若按天分页请求 =", total_pairs)
