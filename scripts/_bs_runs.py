"""把「封板日 + 其后 10 个交易日」合并成连续区间，估算真实请求数。"""
import os
import sys

import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import data_loader as dl
from limitup import labels as lb

d = lb.add_forward_fields(dl.load_daily(None))
d = d.filter(pl.col("date") >= pl.lit("2020-01-01").str.to_date())
pool = d.filter(pl.col("is_sealed"))
cal = sorted(d["date"].unique().to_list())
idx = {c: i for i, c in enumerate(cal)}

need = {}
for sym, dt_ in zip(pool["symbol"].to_list(), pool["date"].to_list()):
    i = idx[dt_]
    need.setdefault(sym, set()).update(range(i, min(i + 11, len(cal))))

# 合并：相邻（间隔 <= gap）的日期并成一段
tot_runs = 0
tot_days = 0
runs_hist = {}
for sym, s in need.items():
    arr = sorted(s)
    tot_days += len(arr)
    runs = 1
    for a, b in zip(arr, arr[1:]):
        if b - a > 1:
            runs += 1
    tot_runs += runs
    runs_hist[runs] = runs_hist.get(runs, 0) + 1

print("股票", len(need), "需抓 (股票,交易日)", tot_days)
print("不合并间隔 → 连续区间总数", tot_runs)
print("每票区间数分布（前 8）",
      sorted(runs_hist.items(), key=lambda x: -x[1])[:8])

print()
print("=== 加大允许间隔（少量冗余天数换取更少请求）===")
for max_gap in (1, 3, 5, 10, 20, 40):
    r = 0
    extra = 0
    for sym, s in need.items():
        arr = sorted(s)
        r += 1
        for a, b in zip(arr, arr[1:]):
            if b - a > max_gap:
                r += 1
            else:
                extra += b - a - 1
    print(f"  间隔<={max_gap:2d}: 请求 {r:6d}  冗余天数 {extra:7d}  "
          f"≈{r * 2 / 3600:.1f} 小时(按 2s/请求)")

print()
print("=== 若只抓封板日当天（不含持有窗口）===")
r = 0
for sym, s in need.items():
    arr = sorted(s)
    r += 1
    for a, b in zip(arr, arr[1:]):
        if b - a > 3:
            r += 1
print(f"  请求 ~{r}")
