"""单票小窗口：核对 baostock 5 分钟不复权价与 TSP raw_close 是否一致。"""
import os
import sys
import time

import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import baostock as bs

from limitup import data_loader as dl

LOG = r"D:\TSP\打板\logs\bs_full.log"
open(LOG, "w").close()


def w(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(m + "\n")


bs.login()
for code, sym in [("sh.600000", "600000.SH"), ("sz.000001", "000001.SZ"),
                  ("sz.300750", "300750.SZ")]:
    t = time.time()
    rs = bs.query_history_k_data_plus(
        code, "date,time,open,high,low,close",
        start_date="2026-11-17", end_date="2026-12-02",
        frequency="5", adjustflag="3")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    el = time.time() - t
    w(f"{code} rows={len(rows)} {el:.1f}s err={rs.error_code}")
    if not rows:
        continue
    df = pl.DataFrame(rows, schema=["date", "time", "open", "high", "low", "close"],
                      orient="row")
    df = df.with_columns([pl.col(c).cast(pl.Float64)
                          for c in ("open", "high", "low", "close")])
    df = df.with_columns([pl.col("date").str.to_date(),
                          pl.col("time").str.slice(8, 4).alias("hm")])
    daily = dl.load_daily(None, [sym])
    daily = daily.filter(pl.col("date") >= pl.lit("2026-11-17").str.to_date())
    last = (df.group_by("date").agg(pl.col("close").last().alias("bs_close"))
            .join(daily.select(["date", "raw_close"]), on="date", how="inner"))
    if last.height:
        err = (last["bs_close"] - last["raw_close"]).abs().max()
        w(f"  {sym} 重合 {last.height} 日，日末收盘 vs raw_close 最大差 {err:.6f}")
    # 10:00 bar 是否可用
    has10 = df.filter(pl.col("hm") == "1000")
    w(f"  {sym} 10:00 bar 数 {has10.height}，每日 bar 数中位 "
      f"{df.group_by('date').len()['len'].median()}")
bs.logout()
w("DONE")
