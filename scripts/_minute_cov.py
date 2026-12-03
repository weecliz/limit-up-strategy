"""逐日分钟线覆盖率盘点：涨停池在 10:00 时点的分钟线可得比例。

用途：决定 v6.6 回测窗口能扩到多少天。README 说只有 13 天全市场覆盖，
但 ``kline_minute`` 目录下有 400 个日期分区，先核实真实覆盖再谈扩窗。
"""
from __future__ import annotations

import os
import sys

import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import data_loader as dl  # noqa: E402
from limitup import labels as lb  # noqa: E402

OUT = r"D:\TSP\打板\reports\_minute_cov.csv"


def main() -> None:
    daily = lb.add_forward_fields(dl.load_daily(None))
    recs = []
    for d in dl.minute_days():
        p = dl.minute_file(d)
        if not os.path.exists(p):
            continue
        day = daily.filter(pl.col("date") == pl.lit(d).str.to_date())
        pool = day.filter(pl.col("is_touched"))
        if not pool.height:
            continue
        m = pl.read_parquet(p, columns=["symbol", "datetime"])
        m = m.with_columns(
            (pl.col("datetime").dt.hour().cast(pl.Int32) * 60
             + pl.col("datetime").dt.minute().cast(pl.Int32)).alias("mi"))
        allsyms = set(m["symbol"].unique().to_list())
        at10 = set(m.filter(pl.col("mi") <= 600)["symbol"].unique().to_list())
        psym = pool["symbol"].to_list()
        n = len(psym)
        recs.append({
            "date": d,
            "n_minute_symbols": len(allsyms),
            "n_pool": n,
            "cov_all": round(sum(s in allsyms for s in psym) / n, 4) if n else 0.0,
            "cov_1000": round(sum(s in at10 for s in psym) / n, 4) if n else 0.0,
        })
        print(recs[-1], flush=True)

    df = pl.DataFrame(recs)
    df.write_csv(OUT)
    full = df.filter(pl.col("cov_1000") >= 0.95)
    print(f"\n总分区日 {df.height}；10:00 覆盖 >=95% 的 {full.height} 天")
    print(f"日期区间 {full['date'].min()} ~ {full['date'].max()}")
    print(f"\n写入 {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
