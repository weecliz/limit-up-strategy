"""远端抓取器：只依赖 pandas + baostock，不依赖 local limitup 包。

为什么单独写
------------
本地 `scripts/bs_fetch_5m.py` 要读 `D:/TSP/data` 的 8GB 日线来推导「每只票
要抓哪些日期」。服务器上没有这些数据，把整个仓库同步过去太重，也没必要。

本脚本读一个**计划 CSV**（`scripts/bs_plan_export.py` 导出的
`symbol,start,end`），逐段拉 baostock 5 分钟线，按股票存 parquet。

用法（服务器上）：
    python3.11 fetch_remote.py --plan shard0.csv --out ./minute5
    nohup python3.11 fetch_remote.py --plan shard0.csv --out ./minute5 \
        > fetch.log 2>&1 &

关键约束（与本地抓取器一致）
----------------------------
* baostock 单次上限 24000 行（超过报 `err=10001001` 且数据被截断），
  计划已在导出时按 400 交易日切块。
* 服务端限频，过快返回 `err=10001011 黑名单用户`。必须串行 + 每条
  `time.sleep(THROTTLE)`；命中黑名单要退避，不能硬重试。
* `adjustflag='3'` 不复权；volume 单位是**股**（本地 TSP 是手，差 100 倍）。
* 断点续跑：已完成（parquet 里已有该区间的日期）就跳过。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

import pandas as pd

THROTTLE = 0.4
BAN_WAIT = 1800
BAN_RETRY = 8
FIELDS = "date,time,open,high,low,close,volume,amount"


def log(msg: str, path: str | None = None) -> None:
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def fetch(bs, code: str, start: str, end: str) -> pd.DataFrame | None:
    rs = bs.query_history_k_data_plus(
        code, FIELDS, start_date=start, end_date=end,
        frequency="5", adjustflag="3")
    if rs is None:
        log(f"  ! {code} {start}..{end} 返回 None（参数被拒）")
        return None
    if rs.error_code == "10001011":
        raise RuntimeError("BANNED")
    if rs.error_code != "0":
        log(f"  ! {code} {start}..{end} err={rs.error_code} {rs.error_msg}")
        return None
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    time.sleep(THROTTLE)
    if not rows:
        return pd.DataFrame(columns=FIELDS.split(","))
    df = pd.DataFrame(rows, columns=FIELDS.split(","))
    for c in ("open", "high", "low", "close", "volume", "amount"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["hm"] = df["time"].str.slice(8, 4)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="计划 CSV（symbol,start,end）")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    logf = a.log or os.path.join(a.out, "fetch.log")
    plan = pd.read_csv(a.plan, dtype=str)
    log(f"计划 {len(plan)} 段 / {plan['symbol'].nunique()} 只", logf)

    import baostock as bs

    def login() -> None:
        lg = bs.login()
        if lg.error_code == "10001011":
            raise RuntimeError("BANNED")
        if lg.error_code != "0":
            log(f"login 失败 {lg.error_code} {lg.error_msg}", logf)
            raise SystemExit(1)

    login()
    bans = 0
    t0 = time.time()
    n_made = 0
    try:
        by_sym = plan.groupby("symbol", sort=False)
        for i, (sym, g) in enumerate(by_sym, 1):
            code = ("sh." if sym.endswith(".SH") else "sz.") + sym.split(".")[0]
            path = os.path.join(a.out, sym.replace(".", "_") + ".parquet")
            have = set()
            if os.path.exists(path):
                try:
                    have = set(pd.read_parquet(path, columns=["date"])["date"].astype(str))
                except Exception:
                    have = set()
            parts = []
            for _, r in g.iterrows():
                if r["start"] in have and r["end"] in have:
                    continue                      # 该段已抓
                try:
                    df = fetch(bs, code, r["start"], r["end"])
                except RuntimeError:
                    bans += 1
                    if bans > BAN_RETRY:
                        log(f"连续 {bans} 次命中黑名单，停止", logf)
                        return
                    log(f"!! 黑名单，退避 30 分钟（{bans}/{BAN_RETRY}）", logf)
                    bs.logout()
                    time.sleep(BAN_WAIT)
                    login()
                    continue
                if df is not None and len(df):
                    df["symbol"] = sym
                    df["bs_code"] = code
                    parts.append(df)
            if parts:
                new = pd.concat(parts, ignore_index=True)
                if have:
                    old = pd.read_parquet(path)
                    new = pd.concat([old, new], ignore_index=True)
                new = (new.drop_duplicates(subset=["date", "time"], keep="first")
                       .sort_values(["date", "time"]))
                new.to_parquet(path, index=False)
                n_made += 1
                el = (time.time() - t0) / 60
                eta = el / i * (len(by_sym) - i)
                log(f"[{i}/{len(by_sym)}] {sym} 累计 {len(new)} 行，"
                    f"已用 {el:.1f} 分，预计剩余 {eta:.0f} 分", logf)
    finally:
        try:
            bs.logout()
        except Exception:
            pass
    log(f"完成 {n_made} 只，总耗时 {(time.time() - t0) / 60:.1f} 分", logf)


if __name__ == "__main__":
    main()
