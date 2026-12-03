# -*- coding: utf-8 -*-
"""评估同花顺 .min 数据对 TSP 分钟库的增量价值。

结论框架：
  1. 时间窗口：THS 25 天 vs TSP 398 天（但 TSP 仅 11 天全市场覆盖）
  2. 标的市场：THS 有北交所 2114 只；TSP 分钟库 BJ=0
  3. 重合标的的数据一致性
"""
import glob
import os
import sys

import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ths_his

BASE = r"D:\Program Files (x86)\同花顺软件\同花顺\history"
TSP_MIN = r"D:\TSP\data\kline_minute"
TSP_DAY = r"D:\TSP\data\kline_daily_enriched"

print("=" * 74)
print("1. 时间窗口对比")
print("=" * 74)
tsp_days = sorted(x.split("=")[1] for x in os.listdir(TSP_MIN) if x.startswith("date="))
# 找出全市场覆盖的日期
full = []
for d in tsp_days:
    try:
        n = pl.read_parquet(f"{TSP_MIN}/date={d}/part.parquet", columns=["symbol"])["symbol"].n_unique()
        if n >= 3000:
            full.append(d)
    except Exception:
        pass
print(f"TSP 分钟分区总数: {len(tsp_days)}  {tsp_days[0]} ~ {tsp_days[-1]}")
print(f"TSP 全市场覆盖(>=3000只): {len(full)} 天  {full[0] if full else '-'} ~ {full[-1] if full else '-'}")

b = ths_his.bars(os.path.join(BASE, "shase", "min", "1A0001.min"))
ths_days = len(b) // 241
print(f"THS .min 覆盖: {ths_days} 个交易日（所有文件一致）")

print("\n" + "=" * 74)
print("2. 标的市场对比")
print("=" * 74)
tsp_syms = set(pl.read_parquet(
    f"{TSP_MIN}/date={full[-1]}/part.parquet", columns=["symbol"])["symbol"].unique().to_list())
ths_files = {}
for sub, market in [("shase/min", "SH"), ("sznse/min", "SZ"), ("stb/min", "BJ")]:
    fs = glob.glob(os.path.join(BASE, sub.replace("/", os.sep), "*.min"))
    ths_files[market] = fs
    print(f"THS {market}: {len(fs):5d} 文件")

print(f"\nTSP 分钟标的: {len(tsp_syms)}")
for m in ["SH", "SZ", "BJ"]:
    print(f"  TSP {m}: {len([s for s in tsp_syms if s.endswith('.' + m)])}")

print("\n" + "=" * 74)
print("3. 重合度：THS 独有 vs TSP 独有")
print("=" * 74)


def ths_code(path):
    """从文件名反推 TSP 风格 symbol。"""
    name = os.path.basename(path).replace(".min", "")
    parts = os.path.normpath(path).split(os.sep)
    # 路径形如 .../history/<market>/min/<code>.min
    sub = parts[-3] if len(parts) >= 3 else ""
    if sub == "stb":
        return f"{name}.BJ"
    if sub == "shase":
        # 6/9 开头为沪市股票，1A/1B 为指数
        if name.startswith(("1A", "1B")):
            return None
        return f"{name}.SH"
    if sub == "sznse":
        if name.startswith("399"):
            return None
        return f"{name}.SZ"
    return None


ths_syms = set()
for m, fs in ths_files.items():
    for f in fs:
        c = ths_code(f)
        if c:
            ths_syms.add(c)

print(f"THS 个股标的: {len(ths_syms)}")
print(f"TSP 分钟标的: {len(tsp_syms)}")
print(f"THS 独有（TSP 分钟库没有）: {len(ths_syms - tsp_syms)}")
print(f"TSP 独有: {len(tsp_syms - ths_syms)}")
print(f"交集: {len(ths_syms & tsp_syms)}")

bj_only = {s for s in ths_syms - tsp_syms if s.endswith(".BJ")}
print(f"\n其中北交所: {len(bj_only)} 只  <- TSP 分钟库 BJ 完全为 0")

print("\n" + "=" * 74)
print("4. 数据一致性（抽样比对重合标的的最后一天）")
print("=" * 74)
sample = sorted(ths_syms & tsp_syms)[:5]
for sym in sample:
    sub = "shase" if sym.endswith(".SH") else "sznse"
    path = os.path.join(BASE, sub, "min", sym.split(".")[0] + ".min")
    if not os.path.exists(path):
        continue
    try:
        bars = ths_his.bars(path)
    except Exception as e:
        print(f"{sym}: 解码失败 {str(e)[:40]}")
        continue
    # 最后一天
    last_day = len(bars) // 241 - 1
    ths_last = [x for x in bars if x[0] == last_day]
    if not ths_last:
        continue
    ths_close = ths_last[-1][5]
    ths_high = max(x[3] for x in ths_last)
    ths_low = min(x[4] for x in ths_last)
    # TSP 同日
    d = pl.read_parquet(f"{TSP_MIN}/date={full[-1]}/part.parquet")
    t = d.filter(pl.col("symbol") == sym)
    if not t.height:
        print(f"{sym}: TSP 无此标的")
        continue
    tc = t["close"][0]
    print(f"{sym}: THS收盘={ths_close:.2f} TSP收盘={tc:.2f} 差={abs(ths_close-tc):.2f}")

print("\n" + "=" * 74)
print("5. 增量结论")
print("=" * 74)
print(f"- 时间：THS {ths_days} 天 vs TSP 全市场 {len(full)} 天 -> THS 无时间增量")
print(f"- 标的：THS 独有 {len(ths_syms - tsp_syms)} 只，主要是北交所 {len(bj_only)} 只")
print(f"  -> TSP 分钟库完全缺北交所，这是 THS 的唯一实质增量")
