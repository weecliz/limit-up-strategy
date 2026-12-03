"""服务器端：提取 10:00 之后的「能不能买到」信息。

为什么需要
----------
`pre1000_buy1000.py` 发现：10:00 时已在涨停价的 756 笔（占可交易封板样本
17.4%），若按涨停价成交，T+2 净 +1.30%（t=+7.75）。但「10:00 挂在涨停价」
能否成交是**排队问题**，不能假设成交。

唯一可判定的必要条件：这只票在 10:00 之后**有没有再次打开涨停**。
只要 `min(low) < limit_px`（10:00 之后），就说明封单被砸开过，定单能成交；
否则就是全天封死，买不到。`limit_px` 本地日线面板里有，这里只导出价格
无关的量，避免把日线也搬到服务器。

输出：`post1000.csv`
    symbol,date,lo_after,hi_after,cl_1500,amt_after,n_after,n_limit_after
含义（全部只含 hm > '1000' 的 bar）：
    lo_after        10:00 后最低价（与 limit_px 比较判是否开板）
    hi_after        10:00 后最高价
    cl_1500         收盘价（bar 结束时刻 1500）
    amt_after       10:00 后成交额
    n_after         10:00 后 bar 数（正常 42）
    n_limit_after   10:00 后 bar 数（与 n_after 相同；保留列以便校验）

用法：
    python3 extract_post1000.py --dir ./minute5 --out ./post1000.csv
"""
from __future__ import annotations

import argparse
import glob
import os

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="./minute5")
    ap.add_argument("--out", default="./post1000.csv")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.dir, "*.parquet")))
    print(f"{len(files)} 个 symbol 文件", flush=True)
    cols = ["symbol", "date", "time", "low", "high", "close", "amount"]
    acc: list[pd.DataFrame] = []
    for i, p in enumerate(files, 1):
        try:
            t = pd.read_parquet(p, columns=cols)
        except Exception as e:  # noqa: BLE001
            print(f"  跳过 {os.path.basename(p)}: {e}", flush=True)
            continue
        # 注意：不能用 str.slice(8, 4)——pandas 3.x 把它当成 [8:4]（空）
        t["hm"] = t["time"].str[8:12]
        t["date"] = t["date"].astype(str)
        post = t[t["hm"] > "1000"]
        if post.empty:
            continue
        g = post.groupby(["symbol", "date"], sort=False)
        acc.append(pd.DataFrame({
            "symbol": g["symbol"].first().values,
            "date": g["date"].first().values,
            "lo_after": g["low"].min().values,
            "hi_after": g["high"].max().values,
            "cl_1500": g["close"].last().values,
            "amt_after": g["amount"].sum().values,
            "n_after": g.size().values,
        }))
        if i % 200 == 0:
            print(f"  {i}/{len(files)}，累计 "
                  f"{sum(len(x) for x in acc)} 行", flush=True)
    if not acc:
        print("没有产出")
        return
    out = pd.concat(acc, ignore_index=True)
    out.to_csv(a.out, index=False, encoding="utf-8")
    print(f"写出 {len(out)} 行 → {a.out}"
          f"（{os.path.getsize(a.out) / 1e6:.1f} MB）", flush=True)
    print(f"覆盖 {out['symbol'].nunique()} 只 / {out['date'].nunique()} 天",
          flush=True)


if __name__ == "__main__":
    main()
