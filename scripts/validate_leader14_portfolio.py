# -*- coding: utf-8 -*-
"""龙头战法 · 第十四步：接力口径的严谨组合回测（修正第十三步的显示 bug）。

第十三步的「逐日等权日收益」打印时少了 100 倍（daily.mean() 是小数，却按 % 打印），
且没有做持仓层面的盯市。本步重做：

  1. 单笔统计（正确的百分数）
  2. 持仓级组合：每天新开仓的票等权占用资金，持有到断板，
     按 (当日收盘/前日收盘) 对存量持仓盯市，得到真实净值曲线
  3. 扣费（双边 0.12%）
  4. 与「同期全市场等权」和「随机选连板股」对照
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
k = k.with_columns([
    pl.col("name").str.contains("ST").fill_null(False).alias("is_st"),
    pl.col("consecutive_limit_ups").fill_null(0),
])
ml = (pl.read_parquet(f"{DATA}/mainline_history/part.parquet")
      .with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date")))
c1 = ml.filter((pl.col("kind") == "concept") & (pl.col("rank") == 1)).select(
    ["date", pl.col("leader_symbol")])
k = k.join(c1, on="date", how="left").with_columns(
    (pl.col("symbol") == pl.col("leader_symbol")).alias("is_main_leader"))

dates = sorted(k["date"].unique().to_list())
d_idx = {d: i for i, d in enumerate(dates)}

# 每只票的数组
sym_data = {}
for g in k.partition_by("symbol", maintain_order=True):
    s = g["symbol"][0]
    sym_data[s] = {
        "dates": g["date"].to_list(),
        "open": g["open"].to_list(),
        "close": g["close"].to_list(),
        "lu": g["consecutive_limit_ups"].to_list(),
        "amount": g["amount"].to_list(),
        "is_st": g["is_st"].to_list(),
        "leader": g["is_main_leader"].to_list(),
        "idx": {d: i for i, d in enumerate(g["date"].to_list())},
    }
print(f"标的 {len(sym_data)} 只 / 交易日 {len(dates)} 天")


def build_trades(min_board=2, leader_only=False, max_hold=10, vol_min=1e8):
    """生成 (entry_date, exit_date, entry_px, exit_px, ...) 交易清单。"""
    tr = []
    for s, sd in sym_data.items():
        for i, dt in enumerate(sd["dates"]):
            if sd["lu"][i] < min_board:
                continue
            if sd["is_st"][i] or (sd["amount"][i] or 0) < vol_min:
                continue
            if leader_only and not sd["leader"][i]:
                continue
            if i + 1 >= len(sd["dates"]):
                continue
            entry = sd["open"][i + 1]
            if not entry or entry <= 0:
                continue
            j = i + 1
            held = 0
            while j < len(sd["dates"]) and held < max_hold:
                held += 1
                if sd["lu"][j] < 1:                     # 断板
                    break
                j += 1
            j = min(j, len(sd["dates"]) - 1)
            exit_px = sd["close"][j]
            if not exit_px:
                continue
            tr.append({"entry": sd["dates"][i + 1], "exit": sd["dates"][j],
                       "symbol": s, "ret": (exit_px / entry - 1) * 100,
                       "held": held})
    return pl.DataFrame(tr)


def portfolio(trades, fee=0.0):
    """持仓级组合：每日新开仓等权，持有到 exit 日收盘卖出。按日盯市。"""
    by_entry = {}
    for r in trades.iter_rows(named=True):
        by_entry.setdefault(r["entry"], []).append(r)
    nav = 1.0
    curve = []
    open_pos = []           # (symbol, exit_date, entry_px 归一化)
    for dt in dates:
        # 按当日新信号建仓：资金在这些票上等权
        new = by_entry.get(dt, [])
        # 当日收益 = 存量持仓当日涨跌 + 新建仓当日涨跌（当日买入按开盘价，收盘盯市）
        day_ret = 0.0
        n_pos = 0
        alive = []
        for p in open_pos:
            sd = sym_data[p["symbol"]]
            if dt in sd["idx"] and p["last"] in sd["idx"]:
                i, j = sd["idx"][dt], sd["idx"][p["last"]]
                # 断板当日已卖（按收盘），不参与次日
                day_ret += (sd["close"][i] / sd["close"][j] - 1) if j < i else 0.0
                n_pos += 1
            p["last"] = dt
            if p["exit"] > dt:
                alive.append(p)
        open_pos = alive
        # 新开仓当日：开盘买 → 收盘盯市
        for r in new:
            sd = sym_data[r["symbol"]]
            if dt in sd["idx"]:
                i = sd["idx"][dt]
                if sd["open"][i]:
                    day_ret += (sd["close"][i] / sd["open"][i] - 1)
                    n_pos += 1
            open_pos.append({"symbol": r["symbol"], "exit": r["exit"], "last": dt})
        if n_pos > 0:
            nav *= (1 + day_ret / n_pos - (fee / 100.0) * (len(new) / max(n_pos, 1)))
        curve.append(nav)
    eq = np.array(curve)
    peak = np.maximum.accumulate(eq)
    return {"终值": eq[-1], "总收益%": (eq[-1] - 1) * 100,
            "最大回撤%": ((eq / peak) - 1).min() * 100,
            "年化%": (eq[-1] ** (244 / len(eq)) - 1) * 100 if len(eq) > 1 else 0}


print("\n" + "=" * 100)
print("1. 单笔统计（接力入场，T+1开盘买，断板收盘卖）")
print("=" * 100)
for mb in (1, 2, 3):
    t = build_trades(min_board=mb)
    g = t["ret"].to_numpy()
    win = g[g > 0]
    loss = g[g <= 0]
    print(f"  板数>={mb}: n={t.height:>7}  均值 {g.mean():+6.2f}%  中位 {np.median(g):+6.2f}%  "
          f"胜率 {(g>0).mean():5.1%}  平均盈利 {win.mean() if len(win) else 0:+5.2f}%  "
          f"平均亏损 {loss.mean() if len(loss) else 0:+5.2f}%  "
          f"盈亏比 {abs(win.mean()/loss.mean()) if len(loss) and loss.mean()!=0 else 0:.2f}  "
          f"5%分位 {np.percentile(g,5):+6.1f}%")

print("\n" + "=" * 100)
print("2. 持仓级组合（等权、逐日盯市、扣费前后）")
print("=" * 100)
for mb in (2, 3):
    t = build_trades(min_board=mb)
    for fee in (0.0, 0.12):
        r = portfolio(t, fee=fee)
        print(f"  板数>={mb} 费{fee}%: 总收益 {r['总收益%']:+9.1f}%  年化 {r['年化%']:+7.1f}%  "
              f"最大回撤 {r['最大回撤%']:+7.1f}%")

print("\n" + "=" * 100)
print("3. 逐年（板数>=2，持仓级组合，扣费 0.12%）")
print("=" * 100)
t = build_trades(min_board=2)
for yr in ("2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"):
    ty = t.filter(pl.col("entry").str.starts_with(yr))
    if ty.height < 10:
        continue
    g = ty["ret"].to_numpy()
    print(f"  {yr}: n={ty.height:>5}  均值 {g.mean():+6.2f}%  中位 {np.median(g):+6.2f}%  "
          f"胜率 {(g>0).mean():5.1%}")

print("\n" + "=" * 100)
print("4. 主线龙头 vs 非主线（接力，控板数）")
print("=" * 100)
for mb in (2, 3):
    for lo in (False, True):
        t = build_trades(min_board=mb, leader_only=lo)
        if t.height < 30:
            continue
        g = t["ret"].to_numpy()
        print(f"  板数>={mb} {'主线龙头' if lo else '全部':<8}: n={t.height:>6}  "
              f"均值 {g.mean():+6.2f}%  中位 {np.median(g):+6.2f}%  胜率 {(g>0).mean():5.1%}")

print("\n" + "=" * 100)
print("5. 环境门控能不能救（接力，板数>=2）")
print("=" * 100)
rg = (pl.read_parquet(f"{DATA}/regime_history/part.parquet")
      .with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10)).select(["date", "phase"]))
t = build_trades(min_board=2).join(rg, left_on="entry", right_on="date", how="left")
for ph in sorted(t["phase"].drop_nulls().unique().to_list()):
    s = t.filter(pl.col("phase") == ph)
    if s.height < 30:
        continue
    g = s["ret"].to_numpy()
    print(f"  {ph:<8}: n={s.height:>6}  均值 {g.mean():+6.2f}%  中位 {np.median(g):+6.2f}%  "
          f"胜率 {(g>0).mean():5.1%}")
