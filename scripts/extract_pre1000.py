"""服务器端：从 5 分钟 parquet 提取 10:00 前形态特征，输出紧凑 CSV。

为什么在服务器上算
------------------
5 分钟原始数据总量约 100MB+（压缩后），逐块下载到本机要几十次调用。
真正的分析只需「每只票每天 10:00 前的 7 个形态特征」，压缩后只有几 MB。
所以：**原始数据留在服务器，只把特征传回来**。

特征全部只用 `hm <= '1000'` 的 bar（10:00 前可观测），因此后续用它做
T+2 出场决策不违反 T+1（AGENTS.md §2.3）。

输入：`./minute5/*.parquet`（`fetch_remote.py` 产出，按 symbol 存放）
输出：`./pre1000.csv`，列：
    symbol,date,f_open_chg,f_pre1000_ret,f_pre1000_hi,f_pre1000_lo,f_vwap_dev,f_red,f_nbar,amt10
含义：
    f_open_chg    首根 bar 收盘相对其开盘（09:30–09:35 内部涨跌）
    f_pre1000_ret 10:00 收盘相对首根开盘
    f_pre1000_hi  10:00 前最高相对首根开盘
    f_pre1000_lo  10:00 前最低相对首根开盘
    f_vwap_dev    10:00 前 VWAP 相对 10:00 收盘（正=均价高于现价，走弱）
    f_red         10:00 前收阳 bar 占比
    f_nbar        10:00 前 bar 数（完整性检查，正常 6 根：0935/0940/0945/0950/0955/1000）
    amt10         10:00 前成交额（元）

用法：
    python3.11 extract_pre1000.py --dir ./minute5 --out ./pre1000.csv
"""
from __future__ import annotations

import argparse
import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd


def feats(day: pd.DataFrame) -> pd.DataFrame:
    """单日单票的 10:00 前特征；输入需已按 symbol,time 排序。"""
    pre = day[day["hm"] <= "1000"]
    if pre.empty:
        return pd.DataFrame()
    g = pre.groupby("symbol", sort=False)
    o1 = g["open"].first()
    c1 = g["close"].first()
    c10 = g["close"].last()
    hi = g["high"].max()
    lo = g["low"].min()
    amt = g["amount"].sum()
    vol = g["volume"].sum().replace(0, np.nan)
    nbar = g.size()
    red = (pre["close"] > pre["open"]).groupby(pre["symbol"], sort=False).mean()
    tpv = ((pre["high"] + pre["low"] + pre["close"]) / 3 * pre["volume"]) \
        .groupby(pre["symbol"], sort=False).sum()
    out = pd.DataFrame({
        "symbol": o1.index,
        "f_open_chg": c1.values / o1.values - 1,
        "f_pre1000_ret": c10.values / o1.values - 1,
        "f_pre1000_hi": hi.values / o1.values - 1,
        "f_pre1000_lo": lo.values / o1.values - 1,
        "f_vwap_dev": (tpv.values / vol.values) / c10.values - 1,
        "f_red": red.values,
        "f_nbar": nbar.values,
        "amt10": amt.values,
    })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="./minute5")
    ap.add_argument("--out", default="./pre1000.csv")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.dir, "*.parquet")))
    print(f"{len(files)} 个 symbol 文件", flush=True)
    cols = ["symbol", "date", "time", "open", "high", "low", "close",
            "volume", "amount"]
    acc: list[pd.DataFrame] = []
    for i, p in enumerate(files, 1):
        try:
            t = pd.read_parquet(p, columns=cols)
        except Exception as e:  # noqa: BLE001
            print(f"  跳过 {os.path.basename(p)}: {e}", flush=True)
            continue
        t["date"] = t["date"].astype(str)
        # hm 不能信任 parquet 里存的列：fetch_remote 用的
        # `str.slice(8, 4)` 在 pandas 3.x 被解释为 [8:4] → 全空串，
        # 空串 `<= "1000"` 恒真会把全天 bar 当成 10:00 前（前视）。
        # 统一从 time 重新推导（time 形如 20251219093500000）。
        t["hm"] = t["time"].str[8:12]
        for d, day in t.groupby("date", sort=False):
            f = feats(day.sort_values("hm"))
            if not f.empty:
                f.insert(1, "date", d)
                acc.append(f)
        if i % 200 == 0:
            print(f"  {i}/{len(files)}，累计 {sum(len(x) for x in acc)} 行",
                  flush=True)
    if not acc:
        print("没有产出")
        return
    out = pd.concat(acc, ignore_index=True)
    out.to_csv(a.out, index=False, encoding="utf-8")
    print(f"写出 {len(out)} 行 → {a.out}（{os.path.getsize(a.out) / 1e6:.1f} MB）",
          flush=True)
    print(f"覆盖 {out['symbol'].nunique()} 只 / {out['date'].nunique()} 天",
          flush=True)


if __name__ == "__main__":
    main()
