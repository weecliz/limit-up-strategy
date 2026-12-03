"""第六轮：换入场时点 —— 这是所有前序研究报告都没验证的一步。

前序三份报告的隐含假设都是「T+1 开盘买入」，因此反复撞上同一个墙：
涨停/强势股的收益全部在隔夜跳空里，而跳空买不到。

但「T 日尾盘买入、持到 T+1 尾盘」不同：
你持有过夜，跳空归你。代价是承担隔夜风险。

本脚本对比三种入场时点，全部用同一批信号：
  入口 A：T 日收盘价买入 -> T+1 收盘卖出（吃跳空，承担隔夜风险）
  入口 B：T+1 开盘买入   -> T+1 收盘卖出（前序报告口径，吃不到跳空）
  入口 C：T 日收盘买入   -> 持 H 日收盘卖出（波段）

对照一律为「同日同规模随机选股」，剥离 beta 与择时。
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path("D:/TSP/data/kline_daily_enriched")
REGIME = Path("D:/TSP/data/regime_history/part.parquet")
COST = 0.0012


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
        pl.col("close").rolling_max(20).over("symbol").alias("cl20"),
        pl.col("close").rolling_mean(5).over("symbol").alias("ma5"),
        pl.col("close").rolling_mean(10).over("symbol").alias("ma10"),
        pl.col("close").rolling_mean(20).over("symbol").alias("ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("ma60"),
        pl.col("amount").rolling_mean(20).over("symbol").alias("amt20"),
        pl.col("close").pct_change().over("symbol").rolling_std(20).over("symbol").alias("vol20"),
        pl.col("open").shift(-1).over("symbol").alias("n_open"),
        pl.col("close").shift(-1).over("symbol").alias("n_close"),
        pl.col("close").shift(-2).over("symbol").alias("n2_close"),
        pl.col("close").shift(-3).over("symbol").alias("n3_close"),
        pl.col("close").shift(-5).over("symbol").alias("n5_close"),
    ])
    d = d.with_columns([
        (pl.col("close") / pl.col("h60") - 1).alias("dd60"),
        (pl.col("close") / pl.col("cl20") - 1).alias("dd20"),
        (pl.col("close") / pl.col("ma20") - 1).alias("bias20"),
        (pl.col("close") / pl.col("c1") - 1).alias("d1_ret"),
        (pl.col("amt20") / pl.col("amount")).alias("vol_shrink"),
        ((pl.col("high") - pl.col("low")) / pl.col("c1")).alias("amp"),
        ((pl.col("close") > pl.col("ma5")).cast(pl.Int8)
         + (pl.col("ma5") > pl.col("ma10")).cast(pl.Int8)
         + (pl.col("ma10") > pl.col("ma20")).cast(pl.Int8)
         + (pl.col("ma20") > pl.col("ma60")).cast(pl.Int8)).alias("ma_score"),
    ])
    # 三种入场口径（百分点）
    d = d.with_columns([
        # A: T收盘买 -> T+1收盘卖（吃跳空）
        ((pl.col("n_close") / pl.col("close") - 1) * 100).alias("a1"),
        ((pl.col("n2_close") / pl.col("close") - 1) * 100).alias("a2"),
        ((pl.col("n3_close") / pl.col("close") - 1) * 100).alias("a3"),
        ((pl.col("n5_close") / pl.col("close") - 1) * 100).alias("a5"),
        # B: T+1开盘买 -> T+1收盘卖（前序口径，吃不到跳空）
        ((pl.col("n_close") / pl.col("n_open") - 1) * 100).alias("b1"),
        ((pl.col("n5_close") / pl.col("n_open") - 1) * 100).alias("b5"),
        # 跳空本身
        ((pl.col("n_open") / pl.col("close") - 1) * 100).alias("gap"),
    ])
    return d


def to_mat(d, dts):
    di = {v: i for i, v in enumerate(dts)}
    syms = sorted(d["symbol"].unique().to_list())
    si = {v: i for i, v in enumerate(syms)}
    rows = np.array([di[x] for x in d["date"].to_list()])
    cols = np.array([si[x] for x in d["symbol"].to_list()])
    keys = ["close", "n_open", "n_close", "amount", "dd60", "dd20", "bias20",
            "vol_shrink", "vol20", "ma_score", "a1", "a2", "a3", "a5", "b1", "b5",
            "gap", "d1_ret", "amp", "turnover_rate", "consecutive_limit_ups"]
    mat = {}
    for k in keys:
        mat[k] = np.full((len(dts), len(syms)), np.nan)
        mat[k][rows, cols] = d[k].cast(pl.Float64).to_numpy()
    return mat, syms


def portfolio(mat, score, eig, N, ret_key, dts, rev=True, rng=None):
    """每日买入 top-N（或随机 N），等权持到 ret_key 对应时点卖出。非重叠日收益序列。"""
    ret = mat[ret_key]
    n_d = ret.shape[0]
    daily = np.zeros(n_d)
    for i in range(n_d - 1):
        e = eig[i] & ~np.isnan(ret[i]) & ~np.isnan(score[i])
        idx = np.where(e)[0]
        if idx.size < N:
            continue
        if rng is None:
            o = np.argsort(score[i, idx])
            pick = idx[o[:N]] if rev else idx[o[-N:]]
        else:
            pick = rng.choice(idx, size=N, replace=False)
        daily[i] = np.nanmean(ret[i, pick]) / 100 - COST * 2
    nz = np.where(daily != 0)[0]
    return daily, nz


def report(daily, ctrl, name, hold_days=1):
    nz = np.where(daily != 0)[0]
    if nz.size < 60:
        print(f"  {name:<38} 样本不足 n={nz.size}")
        return None
    a = daily[nz[0]:]
    c = ctrl[nz[0]:]
    d = a - c
    t = d.mean() / (d.std() / np.sqrt(len(d)))
    t_adj = t / np.sqrt(hold_days)
    ann = a.mean() * 244 * 100
    cum = np.cumprod(1 + a)
    mdd = (cum / np.maximum.accumulate(cum) - 1).min()
    print(f"  {name:<38} 年化{ann:+7.1f}%  MDD{mdd * 100:6.1f}%  "
          f"日均{a.mean() * 100:+.3f}%  alpha{d.mean() * 100:+.3f}%  "
          f"t={t:+5.2f} 修正t={t_adj:+5.2f}")
    return {"ann": ann, "mdd": mdd, "alpha": d.mean(), "t_adj": t_adj, "n": len(d)}


def main() -> int:
    print("载入...", flush=True)
    df, regime = load()
    d = build(df)
    dts = sorted(d["date"].unique().to_list())
    mat, syms = to_mat(d, dts)
    print(f"{len(dts)} 天 / {len(syms)} 标的")

    ins = pl.read_parquet(Path("D:/TSP/data/instruments/instruments.parquet"))
    st = set(ins.filter(pl.col("name").str.contains("ST") | pl.col("name").str.contains("退"))["symbol"].to_list())
    stm = np.array([s in st for s in syms])
    base = (mat["amount"] >= 2e7) & ~stm[np.newaxis, :]

    reg = regime.select([pl.col("date").cast(pl.String), pl.col("limit_up")])
    rmap = dict(zip(reg["date"].to_list(), reg["limit_up"].to_list()))
    gate = np.array([(rmap.get(dt.strftime("%Y-%m-%d")) or 0) >= 40 for dt in dts])
    sig = base & np.repeat(gate[:, None], len(syms), axis=1)

    rngs = [np.random.default_rng(s) for s in range(1, 6)]
    N = 10

    routes = {
        "超跌 dd60<-30%": (mat["dd60"], True, sig & (mat["dd60"] < -0.30)),
        "趋势 均线多头4": (mat["ma_score"], False, sig & (mat["ma_score"] >= 4)),
        "涨停 连板>=1": (mat["consecutive_limit_ups"], False, sig & (mat["consecutive_limit_ups"] >= 1)),
        "涨停+低换手<5+低振幅": (mat["turnover_rate"], True,
                          sig & (mat["consecutive_limit_ups"] >= 1)
                          & (mat["turnover_rate"] <= 5) & (mat["amp"] <= 0.08)),
    }
    rets = [("a1", "A: T收盘买→T+1收盘卖(吃跳空)", 1),
            ("a5", "C: T收盘买→持5日", 5),
            ("b1", "B: T+1开盘买→T+1收盘卖(前序口径)", 1)]

    for rname, (score, rev, eig) in routes.items():
        print(f"\n{'=' * 96}\n【{rname}】")
        for rk, rlab, hd in rets:
            daily, _ = portfolio(mat, score, eig, N, rk, dts, rev=rev)
            ctrl = np.mean([portfolio(mat, score, eig, N, rk, dts, rng=r)[0]
                            for r in rngs], axis=0)
            report(daily, ctrl, rlab, hd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
