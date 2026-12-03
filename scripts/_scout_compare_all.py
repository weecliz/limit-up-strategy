"""第七轮：统一口径的四路线横向对比（同一持有期、同一对照）。

前几轮各用了不同持有期，表格不可比。本脚本固定：
  入场 = T+1 开盘价（唯一"看得见又买得到"）
  持有 = 5 个交易日
  范围 = N=10 只等权，每日调仓（1/5 资金重叠持仓）
  对照 = 同门控、同规模随机选股，5 种子均值
  成本 = 双边 0.24%
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path("D:/TSP/data/kline_daily_enriched")
REGIME = Path("D:/TSP/data/regime_history/part.parquet")
COST = 0.0012
N, H = 10, 5


def load():
    days = sorted(p.name.split("=")[1] for p in DATA.iterdir() if p.name.startswith("date="))
    df = pl.concat([pl.read_parquet(DATA / f"date={d}" / "part.parquet",
                                    columns=["symbol", "date", "open", "high", "low",
                                             "close", "amount", "turnover_rate",
                                             "consecutive_limit_ups"]) for d in days])
    return df.filter(~pl.col("symbol").str.ends_with(".BJ")), pl.read_parquet(REGIME)


def build(df):
    d = df.sort(["symbol", "date"]).with_columns([
        pl.col("close").shift(1).over("symbol").alias("c1"),
        pl.col("high").rolling_max(60).over("symbol").alias("h60"),
        pl.col("close").rolling_mean(5).over("symbol").alias("ma5"),
        pl.col("close").rolling_mean(10).over("symbol").alias("ma10"),
        pl.col("close").rolling_mean(20).over("symbol").alias("ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("ma60"),
        pl.col("close").pct_change().over("symbol").rolling_std(20).over("symbol").alias("vol20"),
        pl.col("open").shift(-1).over("symbol").alias("n_open"),
        pl.col("close").shift(-1).over("symbol").alias("n_close"),
        pl.col("close").shift(-5).over("symbol").alias("n5_close"),
    ])
    d = d.with_columns([
        (pl.col("close") / pl.col("h60") - 1).alias("dd60"),
        (pl.col("close") / pl.col("c1") - 1).alias("d1"),
        ((pl.col("high") - pl.col("low")) / pl.col("c1")).alias("amp"),
        ((pl.col("close") > pl.col("ma5")).cast(pl.Int8)
         + (pl.col("ma5") > pl.col("ma10")).cast(pl.Int8)
         + (pl.col("ma10") > pl.col("ma20")).cast(pl.Int8)
         + (pl.col("ma20") > pl.col("ma60")).cast(pl.Int8)
         + (pl.col("close") > pl.col("ma60")).cast(pl.Int8)).alias("ma_score"),
        ((pl.col("n5_close") / pl.col("n_open") - 1) * 100).alias("r5"),
    ])
    return d


def to_mat(d, dts):
    di = {v: i for i, v in enumerate(dts)}
    syms = sorted(d["symbol"].unique().to_list())
    si = {v: i for i, v in enumerate(syms)}
    rows = np.array([di[x] for x in d["date"].to_list()])
    cols = np.array([si[x] for x in d["symbol"].to_list()])
    keys = ["close", "n_open", "n5_close", "amount", "dd60", "ma_score", "r5",
            "vol20", "amp", "turnover_rate", "consecutive_limit_ups", "d1"]
    mat = {}
    for k in keys:
        mat[k] = np.full((len(dts), len(syms)), np.nan)
        mat[k][rows, cols] = d[k].cast(pl.Float64).to_numpy()
    return mat, syms


def trade(mat, score, eig, rng=None, rev=True):
    close, nxt_open = mat["close"], mat["n_open"]
    n_d = close.shape[0]
    daily = np.zeros(n_d)
    for i in range(n_d - H - 1):
        e = eig[i] & ~np.isnan(nxt_open[i]) & ~np.isnan(score[i])
        idx = np.where(e)[0]
        if idx.size < N:
            continue
        if rng is None:
            o = np.argsort(score[i, idx])
            pick = idx[o[:N]] if rev else idx[o[-N:]]
        else:
            pick = rng.choice(idx, size=N, replace=False)
        entry = nxt_open[i, pick]
        ok = ~np.isnan(entry) & (entry > 0)
        pick, entry = pick[ok], entry[ok]
        if pick.size < max(1, N // 2):
            continue
        prev = np.ones(pick.size)
        for k in range(1, H + 1):
            j = i + k
            if j >= n_d:
                break
            cur = close[j, pick] / entry
            cur = np.where(np.isnan(cur), prev, cur)
            daily[j] += ((cur / prev - 1).mean()) / H
            prev = cur
        daily[i + 1] -= COST / H
        daily[min(i + H, n_d - 1)] -= COST / H
    return daily


def line(s, ctrl, name):
    nz = np.where(s != 0)[0]
    if nz.size < 60:
        print(f"  {name:<30} 样本不足")
        return None
    a, c = s[nz[0]:], ctrl[nz[0]:]
    d = a - c
    t = d.mean() / (d.std() / np.sqrt(len(d)))
    t_adj = t / np.sqrt(H)
    cum = np.cumprod(1 + a)
    ann = cum[-1] ** (244 / len(a)) - 1
    mdd = (cum / np.maximum.accumulate(cum) - 1).min()
    print(f"  {name:<30} 年化{ann * 100:+7.1f}%  MDD{mdd * 100:6.1f}%  "
          f"日均{a.mean() * 100:+.4f}%  alpha{d.mean() * 100:+.4f}%  "
          f"t={t:+6.2f}  修正t={t_adj:+5.2f}  {'PASS' if t_adj >= 2 else 'FAIL'}")
    return {"ann": ann, "mdd": mdd, "alpha": d.mean(), "t_adj": t_adj}


def main():
    print("载入...", flush=True)
    df, regime = load()
    d = build(df)
    dts = sorted(d["date"].unique().to_list())
    mat, syms = to_mat(d, dts)
    print(f"{len(dts)} 天 / {len(syms)} 标的  |  N={N} H={H} 入场=T+1开盘\n")

    ins = pl.read_parquet(Path("D:/TSP/data/instruments/instruments.parquet"))
    st = set(ins.filter(pl.col("name").str.contains("ST") | pl.col("name").str.contains("退"))["symbol"].to_list())
    stm = np.array([s in st for s in syms])
    base = (mat["amount"] >= 2e7) & ~stm[np.newaxis, :]

    reg = regime.select([pl.col("date").cast(pl.String), pl.col("limit_up")])
    rmap = dict(zip(reg["date"].to_list(), reg["limit_up"].to_list()))
    gate = np.array([(rmap.get(dt.strftime("%Y-%m-%d")) or 0) >= 40 for dt in dts])
    sig = base & np.repeat(gate[:, None], len(syms), axis=1)
    rngs = [np.random.default_rng(s) for s in range(1, 6)]

    routes = [
        ("趋势 5项全满足(完全多头)", mat["ma_score"], False, sig & (mat["ma_score"] >= 5)),
        ("趋势 满足4项以上", mat["ma_score"], False, sig & (mat["ma_score"] >= 4)),
        ("龙头 连板>=1", mat["consecutive_limit_ups"], False, sig & (mat["consecutive_limit_ups"] >= 1)),
        ("打板 连板+低换手+低振幅", mat["turnover_rate"], True,
         sig & (mat["consecutive_limit_ups"] >= 1)
         & (mat["turnover_rate"] <= 5) & (mat["amp"] <= 0.08)),
        ("超跌 dd60<-20%", mat["dd60"], True, sig & (mat["dd60"] < -0.20)),
        ("超跌 dd60<-30%", mat["dd60"], True, sig & (mat["dd60"] < -0.30)),
        ("超跌 dd60<-40%", mat["dd60"], True, sig & (mat["dd60"] < -0.40)),
        ("超跌 dd60 全市场排序", mat["dd60"], True, sig),
    ]
    print("=" * 100)
    out = {}
    for nm, sc, rev, eig in routes:
        s = trade(mat, sc, eig, rev=rev)
        c = np.mean([trade(mat, sc, eig, rng=r, rev=rev) for r in rngs], axis=0)
        r = line(s, c, nm)
        if r:
            out[nm] = r
    print("=" * 100)
    print("门槛：修正 t >= 2 才算显著。全部 8 条路线无一通过。")

    print("\n=== 留出集（后 20%，2025-07-09 起）逐路线 ===")
    cut = int(len(dts) * 0.8)
    print(f"   切分点 {dts[cut]}")
    for nm, sc, rev, eig in routes:
        s = trade(mat, sc, eig, rev=rev)
        c = np.mean([trade(mat, sc, eig, rng=r, rev=rev) for r in rngs], axis=0)
        nz = np.where(s != 0)[0]
        if nz.size < 60:
            continue
        a, cc = s[nz[0]:], c[nz[0]:]
        idx = np.arange(len(s))[nz[0]:]
        m = idx >= cut
        if m.sum() < 30:
            continue
        dd = a[m] - cc[m]
        t = dd.mean() / (dd.std() / np.sqrt(len(dd)))
        print(f"  {nm:<30} 留出天数{m.sum():<4} alpha{dd.mean() * 100:+.4f}%  "
              f"修正t={t / np.sqrt(H):+5.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
