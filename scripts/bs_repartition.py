"""把按 symbol 存放的 5 分钟 parquet 重分区为按日期存放。

为什么需要
----------
`bs_fetch_5m.py` 按**股票**存盘（`{symbol}.parquet`），因为抓取时是按股票
逐个拉取、断点续跑也以股票为单位。但回测是按**日期**取数——
`load_minute5(d, symbols)` 原本要遍历全部 parquet 才能找到某一天的数据。
抓满 3600 只后，单次日期查询要扫 3600 个文件（约 36M 行 / 2GB），
慢到无法迭代。

重分区后 `{date}.parquet` 一天一个文件，按日期查询只读 1 个文件。
抓取器仍按股票写，重分区可在抓取后跑、也可增量跑（只处理新日期）。

用法：
    python -I -X utf8 scripts/bs_repartition.py            # 增量
    python -I -X utf8 scripts/bs_repartition.py --force    # 全量重做

产物：``D:/TSP/data_bs/minute5_by_date/{YYYY-MM-DD}.parquet``
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from datetime import datetime

import polars as pl

SRC = r"D:\TSP\data_bs\minute5"
DST = r"D:\TSP\data_bs\minute5_by_date"
LOG = r"D:\TSP\打板\logs\bs_repartition.log"


def log(msg: str) -> None:
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="忽略已有分区，全量重做")
    a = ap.parse_args()

    os.makedirs(DST, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SRC, "*.parquet")))
    if not files:
        log("源目录没有 parquet")
        return
    log(f"源 {len(files)} 个 symbol 文件")

    have = set()
    if not a.force:
        have = {os.path.basename(p)[:-8] for p in glob.glob(os.path.join(DST, "*.parquet"))}
        log(f"已有 {len(have)} 个日期分区（增量模式，只补缺失日期）")

    # 逐 symbol 读入、按日期累积，最后按日期写。一次只保留一个 symbol 的行，
    # 内存峰值 ≈ 36M 行 / 天数 的字典，实测可控。
    acc: dict[str, list[pl.DataFrame]] = {}
    t0 = time.time()
    for i, p in enumerate(files, 1):
        try:
            t = pl.read_parquet(p, columns=["symbol", "date", "hm", "open", "high",
                                            "low", "close", "volume", "amount"])
        except Exception as e:  # noqa: BLE001
            log(f"  跳过 {os.path.basename(p)}：{e}")
            continue
        for (d,), g in t.group_by(["date"], maintain_order=True):
            ds = d.isoformat()
            if ds in have:
                continue
            acc.setdefault(ds, []).append(g)
        if i % 200 == 0:
            log(f"  读 {i}/{len(files)}，已缓存 {len(acc)} 天，"
                f"{time.time() - t0:.0f}s")

    log(f"读取完成，{len(acc)} 天待写，{time.time() - t0:.0f}s")
    for ds, parts in sorted(acc.items()):
        out = pl.concat(parts, how="diagonal_relaxed").sort(["symbol", "hm"])
        out.write_parquet(os.path.join(DST, f"{ds}.parquet"))
    log(f"写出 {len(acc)} 个日期分区到 {DST}，总耗时 {time.time() - t0:.0f}s")

    total = len(glob.glob(os.path.join(DST, "*.parquet")))
    size = sum(os.path.getsize(p) for p in glob.glob(os.path.join(DST, "*.parquet")))
    log(f"分区总数 {total}，合计 {size / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
