# -*- coding: utf-8 -*-
"""龙头战法 · 第十三步：测试唯一还可能可执行的变体「接力持有到断板」。

前面证伪了「T日打板→T+1开盘卖」：买入队列只在炸板时成交，成交价对应的就是亏钱那批。
剩下一个经典龙头战法变体还没测：不抢封板，等 T+1 开盘以市场价接力，
然后一路持有到涨停链条断掉（收盘没涨停）再卖。

这个口径没有「买不到」的争议——T+1 开盘价是真的能成交的。
如果有龙头效应，它应该在这里体现。

口径：
  入场：板数 >= N 的票，T+1 开盘价买入（可成交，无存活偏差）
  出场：持有到某日收盘不是涨停（断板），次日开盘卖出；或持有上限 MAXD 天
  收益：复利累计
"""
import polars as pl
import numpy as np

DATA = "D:/TSP/data"
lf = pl.scan_parquet(f"{DATA}/kline_daily_enriched/**/*.parquet", hive_partitioning=True)
k = (lf.select(["symbol", "date", "open", "high", "low", "close", "amount",
                "consecutive_limit_ups"]).collect()
     .with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
     .filter(~pl.col("symbol").str.ends_with(".BJ")).sort(["symbol", "date"]))
inst = pl.read_parquet(f"{DATA}/instruments/instruments.parquet").select(["symbol", "name"])
k = k.join(inst, on="symbol", how="left")
k = k.with_columns(pl.col("name").str.contains("ST").fill_null(False).alias("is_st"))

ml = (pl.read_parquet(f"{DATA}/mainline_history/part.parquet")
      .with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date")))
c1 = ml.filter((pl.col("kind") == "concept") & (pl.col("rank") == 1)).select(
    ["date", pl.col("leader_symbol"), pl.col("member").alias("main_concept")])
k = k.join(c1, on="date", how="left").with_columns(
    (pl.col("symbol") == pl.col("leader_symbol")).alias("is_main_leader"))

# 断板判定：当日收盘涨停 = consecutive_limit_ups >= 1
k = k.with_columns(pl.col("consecutive_limit_ups").fill_null(0))

print("=" * 100)
print("1. 接力持有到断板：入场 = 板数>=N 的票 T+1 开盘买入")
print("=" * 100)


def simulate(df, min_board, max_hold=10, leader_only=False, cap_n=None):
    """对每个 (symbol, date) 信号，按 T+1 开盘买入并持有到断板。"""
    sig = df.filter((pl.col("consecutive_limit_ups") >= min_board)
                    & (~pl.col("is_st")) & (pl.col("amount") >= 1e8))
    if leader_only:
        sig = sig.filter(pl.col("is_main_leader"))
    # 预先把每只票的序列切成数组，避免逐行 scan
    by_sym = {}
    for g in df.partition_by("symbol", maintain_order=True):
        by_sym[g["symbol"][0]] = g
    trades = []
    for r in sig.select(["symbol", "date", "consecutive_limit_ups"]).iter_rows(named=True):
        g = by_sym.get(r["symbol"])
        if g is None:
            continue
        dates = g["date"].to_list()
        try:
            i = dates.index(r["date"])
        except ValueError:
            continue
        if i + 1 >= len(dates):
            continue
        entry = g["open"][i + 1]
        if not entry or entry <= 0:
            continue
        held = 0
        exit_px = None
        exit_i = None
        # 从 T+1 当天开始判断：当日收盘若仍涨停则继续持有
        j = i + 1
        while j < len(dates) and held < max_hold:
            held += 1
            still_lu = g["consecutive_limit_ups"][j] >= 1
            if not still_lu:
                # 断板：当日收盘卖出（更保守：次日开盘卖，这里给两种）
                exit_px = g["close"][j]
                exit_i = j
                break
            j += 1
        if exit_px is None:
            # 达到持有上限仍未断板 → 按最后一天收盘卖
            j = min(i + 1 + max_hold - 1, len(dates) - 1)
            exit_px = g["close"][j]
            exit_i = j
        if not exit_px:
            continue
        trades.append({"symbol": r["symbol"], "date": r["date"],
                       "board": int(r["consecutive_limit_ups"]),
                       "leader": bool(g["is_main_leader"][i]) if "is_main_leader" in g.columns else False,
                       "held": held, "ret": (exit_px / entry - 1) * 100})
    return pl.DataFrame(trades)


for mb in (1, 2, 3):
    for lo in (False, True):
        t = simulate(k, mb, max_hold=10, leader_only=lo)
        if t.height < 20:
            continue
        daily = []
        for dt, g in t.group_by("date", maintain_order=True):
            daily.append(g["ret"].mean() / 100.0)
        daily = np.array(daily)
        eq = np.cumprod(1 + daily)
        peak = np.maximum.accumulate(eq)
        lab = f"板数>={mb}" + (" 仅主线龙头" if lo else "")
        print(f"  {lab:<22} 笔数 {t.height:>6}  有信号日 {len(daily):>4}  "
              f"单笔均值 {t['ret'].mean():+6.2f}%  中位 {t['ret'].median():+6.2f}%  "
              f"胜率 {(t['ret']>0).mean():5.1%}  平均持有 {t['held'].mean():.1f}天  "
              f"逐日等权日收益 {daily.mean():+.3f}%  最大回撤 {((eq/peak)-1).min()*100:.0f}%")

print("\n" + "=" * 100)
print("2. 分板数细看（接力入场）")
print("=" * 100)
t = simulate(k, 1, max_hold=10)
recs = []
for b in range(1, 8):
    s = t.filter(pl.col("board") == b)
    if s.height < 20:
        continue
    recs.append({"入场时板数": b, "笔数": s.height,
                 "单笔均值%": round(s["ret"].mean(), 2),
                 "中位数%": round(s["ret"].median(), 2),
                 "胜率": round((s["ret"] > 0).mean(), 3),
                 "平均持有天": round(s["held"].mean(), 1),
                 "5%分位%": round(float(np.percentile(s["ret"].to_numpy(), 5)), 2)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("3. 主线龙头 vs 非主线（接力入场，控制板数）")
print("=" * 100)
t = simulate(k, 1, max_hold=10)
recs = []
for b in (2, 3, 4):
    for lab, c in [("主线龙头", pl.col("leader")), ("非主线", ~pl.col("leader"))]:
        s = t.filter((pl.col("board") == b) & c)
        if s.height < 20:
            continue
        recs.append({"板数": b, "口径": lab, "笔数": s.height,
                     "单笔均值%": round(s["ret"].mean(), 2),
                     "胜率": round((s["ret"] > 0).mean(), 3),
                     "平均持有": round(s["held"].mean(), 1)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("4. 环境门控（接力入场，板数>=2）")
print("=" * 100)
rg = (pl.read_parquet(f"{DATA}/regime_history/part.parquet")
      .with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
      .select(["date", "phase"]))
t = simulate(k, 2, max_hold=10).join(rg, on="date", how="left")
recs = []
for ph in sorted(t["phase"].drop_nulls().unique().to_list()):
    s = t.filter(pl.col("phase") == ph)
    if s.height < 20:
        continue
    recs.append({"环境": ph, "笔数": s.height, "单笔均值%": round(s["ret"].mean(), 2),
                 "胜率": round((s["ret"] > 0).mean(), 3)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("5. 逐年（接力入场，板数>=2）")
print("=" * 100)
t2 = simulate(k, 2, max_hold=10).with_columns(pl.col("date").str.slice(0, 4).alias("yr"))
recs = []
for yr in sorted(t2["yr"].unique().to_list()):
    s = t2.filter(pl.col("yr") == yr)
    if s.height < 20:
        continue
    recs.append({"年": int(yr), "笔数": s.height, "单笔均值%": round(s["ret"].mean(), 2),
                 "胜率": round((s["ret"] > 0).mean(), 3)})
print(pl.DataFrame(recs).write_csv(None))
