"""导出抓取计划为独立 CSV，供远端服务器（无 limitup 包）直接使用。

为什么需要
----------
本地 `bs_fetch_5m.py` 依赖 `limitup` 包与 `D:/TSP/data` 的日线数据来推导
「每只票要抓哪些日期」。服务器上没有这些数据，也不该为了抓数据把整个仓库
和 8GB 日线同步过去。

本脚本只做一件事：把计划算成一张最简表——
    ``symbol,start,end``
每行是一个**连续的日期区间**（已按 `MERGE_GAP` 合并、按
`MAX_DAYS_PER_CHUNK` 切块）。服务器端脚本读到这张表就能直接调 baostock，
不需要任何本地依赖。

分片：``--shard k/n`` 按 symbol 取模分配给第 k 台机器，保证**各机器抓的
股票不重合**，合并时直接 concat 即可。

产物：``D:/TSP/打板/logs/bs_plan_shard{k}_{n}.csv``
"""
from __future__ import annotations

import argparse
import os
import sys

import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from limitup import data_loader as dl  # noqa: E402
from limitup import labels as lb  # noqa: E402

import bs_fetch_5m as B  # noqa: E402  复用 plan_ranges，口径必须与本地一致


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0, help="第几片（0 起）")
    ap.add_argument("--n", type=int, default=1, help="总片数")
    ap.add_argument("--start", default="2025-12-03")
    ap.add_argument("--hold", type=int, default=12)
    ap.add_argument("--gap", type=int, default=B.MERGE_GAP,
                    help="相邻窗口合并阈值（交易日）")
    a = ap.parse_args()

    B.MERGE_GAP = a.gap
    daily = lb.add_forward_fields(dl.load_daily(None))
    daily = daily.filter(pl.col("date") >= pl.lit(a.start).str.to_date())
    pool = daily.filter(pl.col("is_sealed"))
    cal = sorted(d.isoformat() for d in daily["date"].unique().to_list())
    idx = {c: i for i, c in enumerate(cal)}

    sealed: dict[str, list] = {}
    for sym, d in zip(pool["symbol"].to_list(), pool["date"].to_list()):
        sealed.setdefault(sym, []).append(d.isoformat())
    syms = sorted(sealed, key=lambda s: (-len(sealed[s]), s))

    # 按 symbol 排序后取模分片：确定性、不重合、各片规模接近
    mine = [s for i, s in enumerate(syms) if i % a.n == a.shard]
    rows = []
    for sym in mine:
        if B.bs_code(sym) is None:      # 北交所无 5 分钟线
            continue
        for st, en in B.plan_ranges(sealed[sym], cal, idx, a.hold):
            rows.append({"symbol": sym, "start": st, "end": en})

    out = os.path.join(r"D:\TSP\打板\logs",
                       f"bs_plan_shard{a.shard}_{a.n}.csv")
    pl.DataFrame(rows).write_csv(out)
    est = sum((idx[r["end"]] - idx[r["start"]] + 1) * 48 for r in rows)
    print(f"分片 {a.shard}/{a.n}: {len(mine)} 只 → {len(rows)} 段，"
          f"约 {est / 1e6:.1f}M 行，{out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
