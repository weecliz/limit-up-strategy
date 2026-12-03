"""合并三路抓取的 5 分钟数据（本机 + 两台服务器）成一个统一数据集。

分工
----
* 本机：全量 3581 只（`bs_plan_shard` 未分片，直接抓）
* 服务器1：shard0（1806 只）
* 服务器2：shard1（1806 只）
三份之间**股票不重合**（分片按 symbol 取模），但本机是全量，所以会和
两个分片重叠——合并时**本机优先**覆盖同名列，分片只补本机缺的股票。

流程
----
1. 把服务器上的 parquet 下载到 `D:/TSP/data_bs/minute5_remote/s{0,1}/`
2. 跑本脚本：本机为主、分片补缺 → `D:/TSP/data_bs/minute5_merged/`
3. 跑 `bs_repartition.py` 生成按日期分区（或本脚本直接产出）

用法：
    python -I -X utf8 scripts/bs_merge.py
    python -I -X utf8 scripts/bs_merge.py --by-date   # 顺带产出日期分区
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import time
from datetime import datetime

import polars as pl

ROOT = r"D:\TSP\data_bs"
LOCAL = os.path.join(ROOT, "minute5")
REMOTE = [os.path.join(ROOT, "minute5_remote", "s0"),
          os.path.join(ROOT, "minute5_remote", "s1")]
MERGED = os.path.join(ROOT, "minute5_merged")
BY_DATE = os.path.join(ROOT, "minute5_by_date")
LOG = r"D:\TSP\打板\logs\bs_merge.log"


def log(msg: str) -> None:
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def canon(path: str) -> str:
    """文件名的规范化 symbol：000001_SZ → 000001.SZ。"""
    return os.path.basename(path)[:-8].replace("_", ".")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--by-date", action="store_true", help="同时产出按日期分区")
    a = ap.parse_args()

    os.makedirs(MERGED, exist_ok=True)
    local = {canon(p): p for p in glob.glob(os.path.join(LOCAL, "*.parquet"))}
    log(f"本机 {len(local)} 只")

    remote: dict[str, str] = {}
    for d in REMOTE:
        got = {canon(p): p for p in glob.glob(os.path.join(d, "*.parquet"))}
        log(f"{os.path.basename(d)}: {len(got)} 只")
        for k, v in got.items():
            remote.setdefault(k, v)          # 先到先得，s0 优先

    # 本机为主
    t0 = time.time()
    n_copy = n_skip = 0
    for sym, src in local.items():
        dst = os.path.join(MERGED, os.path.basename(src))
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
            n_skip += 1
            continue
        shutil.copy2(src, dst)
        n_copy += 1
    log(f"本机复制 {n_copy}，跳过 {n_skip}，{time.time() - t0:.0f}s")

    # 远端补缺（且若远端该票行数更多则取并集）
    n_add = n_merge = 0
    for sym, src in remote.items():
        dst = os.path.join(MERGED, os.path.basename(src))
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
            n_add += 1
            continue
        # 两边都有：按 (date,time) 去重合并，防止某一边漏段
        try:
            l = pl.read_parquet(dst)
            r = pl.read_parquet(src)
        except Exception as e:  # noqa: BLE001
            log(f"  读取失败 {sym}: {e}")
            continue
        if r.height > l.height:
            out = (pl.concat([l, r], how="diagonal_relaxed")
                   .unique(subset=["date", "time"], keep="first")
                   .sort(["date", "time"]))
            out.write_parquet(dst)
            n_merge += 1
    log(f"远端补缺 {n_add} 只，并集修正 {n_merge} 只")

    files = glob.glob(os.path.join(MERGED, "*.parquet"))
    size = sum(os.path.getsize(p) for p in files)
    log(f"合并后 {len(files)} 只，{size / 1e6:.1f} MB")

    if a.by_date:
        log("产出按日期分区 ...")
        acc: dict[str, list[pl.DataFrame]] = {}
        for i, p in enumerate(files, 1):
            try:
                t = pl.read_parquet(p, columns=["symbol", "date", "hm", "open",
                                                "high", "low", "close",
                                                "volume", "amount"])
            except Exception:
                continue
            for (d,), g in t.group_by(["date"], maintain_order=True):
                acc.setdefault(d.isoformat(), []).append(g)
            if i % 500 == 0:
                log(f"  读 {i}/{len(files)}，{len(acc)} 天")
        os.makedirs(BY_DATE, exist_ok=True)
        for ds, parts in sorted(acc.items()):
            pl.concat(parts, how="diagonal_relaxed").sort(["symbol", "hm"]) \
              .write_parquet(os.path.join(BY_DATE, f"{ds}.parquet"))
        log(f"日期分区 {len(acc)} 个")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
