"""第四轮：决定性检验 —— 修正基准口径后重跑。

上一轮发现的问题：stats() 的基准（等权全市场）在**所有交易日**累积，
而策略只在环境门控通过的日子持仓。两者持仓日历不同，回归出的 alpha 无意义
（随机对照 t=+2.83 却回归 alpha t=-0.69，自相矛盾）。

修法：基准换成「同门控、同 N、同 H 的随机选股」，多种子取均值。
这样策略与对照的持仓日历、持仓数量、beta 暴露完全一致，
唯一差别就是**选股**。差值即纯粹的选股 alpha。
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path("D:/TSP/data/kline_daily_enriched")
REGIME = Path("D:/TSP/data/regime_history/part.parquet")
COST = 0.0012


def load_panel():
    days = sorted(p.name.split("=")[1] for p in DATA.iterdir() if p.name.startswith("date="))
    df = pl.concat([pl.read_parquet(DATA / f"date={d}" / "part.parquet",
                                    columns=["symbol", "date", "open", "high", "low",
                                             "close", "amount", "turnover_rate",
                                             "consecutive_limit_ups"]) for d in days])
    df = df.filter(~pl.col("symbol").str.ends_with(".BJ"))
    return df, sorted(df["date"].unique().to_list()), pl.read_parquet(REGIME)


def build(df: pl.DataFrame) -> pl.DataFrame:
    d = df.sort(["symbol", "date"]).with_columns([
        pl.col("close").shift(1).over("symbol").alias("c1"),
        pl.col("high").rolling_max(60).over("symbol").alias("h60"),
        pl.col("close").rolling_mean(20).over("symbol").alias("ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("ma60"),
        pl.col("close").rolling_mean(5).over("symbol").alias("ma5"),
        pl.col("close").rolling_mean(10).over("symbol").alias("ma10"),
        pl.col("close").pct_change().over("symbol").rolling_std(20).over("symbol").alias("vol20"),
        pl.col("amount").rolling_mean(20).over("symbol").alias("amt20"),
        pl.col("open").shift(-1).over("symbol").alias("nxt_open"),
        pl.col("close").shift(-1).over("symbol").alias("nxt_close"),
    ])
    d = d.with_columns([
        (pl.col("close") / pl.col("h60") - 1).alias("dd60"),
        (pl.col("close") / pl.col("ma20") - 1).alias("bias20"),
        (pl.col("amt20") / pl.col("amount")).alias("vol_shrink"),
        ((pl.col("nxt_open") / pl.col("close") - 1) >= 0.095).alias("untradable"),
        ((pl.col("close") > pl.col("ma5")).cast(pl.Int8)
         + (pl.col("ma5") > pl.col("ma10")).cast(pl.Int8)
         + (pl.col("ma10") > pl.col("ma20")).cast(pl.Int8)
         + (pl.col("ma20") > pl.col("ma60")).cast(pl.Int8)).alias("ma_score"),
    ])
    return d


def to_matrix(d: pl.DataFrame, dts):
    di = {v: i for i, v in enumerate(dts)}
    syms = sorted(d["symbol"].unique().to_list())
    si = {v: i for i, v in enumerate(syms)}
    mat = {}
    rows = np.array([di[x] for x in d["date"].to_list()])
    cols = np.array([si[x] for x in d["symbol"].to_list()])
    for k in ["close", "open", "nxt_open", "nxt_close", "amount", "dd60",
              "bias20", "vol_shrink", "vol20", "ma_score"]:
        mat[k] = np.full((len(dts), len(syms)), np.nan)
        mat[k][rows, cols] = d[k].cast(pl.Float64).to_numpy()
    return mat, syms


def trade(mat, score, eig_mask, N, H, dts, rev=True, rng=None):
    """通用引擎：eig_mask 为每日可选集合；rng=None 时按 score 选，否则随机选。"""
    close, nxt_open = mat["close"], mat["nxt_open"]
    n_d = close.shape[0]
    daily = np.zeros(n_d)
    for i in range(n_d - H - 1):
        elig = eig_mask[i] & ~np.isnan(nxt_open[i]) & ~np.isnan(score[i])
        idx = np.where(elig)[0]
        if idx.size < N:
            continue
        if rng is None:
            order = np.argsort(score[i, idx])
            pick = idx[order[:N]] if rev else idx[order[-N:]]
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


def summarize(daily, name, n_days=None):
    nz = np.where(daily != 0)[0]
    if nz.size < 100:
        print(f"  {name:<34} 样本不足")
        return None
    r = daily[nz[0]:]
    cum = np.cumprod(1 + r)
    yrs = len(r) / 244
    ann = cum[-1] ** (1 / yrs) - 1
    mdd = (cum / np.maximum.accumulate(cum) - 1).min()
    sharpe = r.mean() / r.std() * np.sqrt(244)
    print(f"  {name:<34} 年化{ann * 100:+7.1f}%  MDD{mdd * 100:6.1f}%  "
          f"夏普{sharpe:5.2f}  日均{r.mean() * 100:+.4f}%")
    return {"ann": ann, "mdd": mdd, "sharpe": sharpe, "r": r}


def main() -> int:
    print("载入...", flush=True)
    df, dts, regime = load_panel()
    d = build(df)
    mat, syms = to_matrix(d, dts)
    print(f"{len(dts)} 天 / {len(syms)} 标的")

    ins = pl.read_parquet(Path("D:/TSP/data/instruments/instruments.parquet"))
    st = set(ins.filter(pl.col("name").str.contains("ST") | pl.col("name").str.contains("退"))["symbol"].to_list())
    stm = np.array([s in st for s in syms])

    base = (mat["amount"] >= 2e7) & ~stm[np.newaxis, :]

    reg = regime.select([pl.col("date").cast(pl.String), pl.col("limit_up")])
    rmap = dict(zip(reg["date"].to_list(), reg["limit_up"].to_list()))
    gate = np.array([(rmap.get(dt.strftime("%Y-%m-%d")) or 0) >= 40 for dt in dts])
    g2 = np.repeat(gate[:, None], len(syms), axis=1)
    sig = base & g2
    print(f"环境门通过 {gate.sum()}/{len(dts)} 天\n")

    # 三种评分：超跌60日高 / 超跌偏离MA20 / 趋势(均线多头)
    routes = {
        "超跌-距60日高": (mat["dd60"], True, sig),
        "超跌-偏离MA20": (mat["bias20"], True, sig),
        "趋势-均线多头": (mat["ma_score"], False, sig),
        "超跌+放量": (mat["dd60"], True, sig & (mat["vol_shrink"] < 0.67)),
    }

    rngs = [np.random.default_rng(s) for s in (1, 2, 3, 4, 5)]
    print("=" * 92)
    print("选股 alpha = 策略日均 - 同门控同规模随机选股日均（5 种子均值）")
    print("=" * 92)
    results = {}
    for nm, (score, rev, eig) in routes.items():
        print(f"\n【{nm}】")
        for N, H in [(10, 3), (10, 5), (20, 5)]:
            s = trade(mat, score, eig, N, H, dts, rev=rev)
            ctrl = np.mean([trade(mat, score, eig, N, H, dts, rng=r) for r in rngs], axis=0)
            nz = np.where(s != 0)[0]
            if nz.size < 100:
                continue
            a, c = s[nz[0]:], ctrl[nz[0]:]
            diff = a - c
            t = diff.mean() / (diff.std() / np.sqrt(len(diff)))
            # 按 H 做重叠修正：有效样本数 ≈ len/H
            t_adj = t / np.sqrt(H)
            print(f"  N={N} H={H}: 策略日均{a.mean() * 100:+.4f}%  随机日均{c.mean() * 100:+.4f}%  "
                  f"alpha{diff.mean() * 100:+.4f}%  t={t:+5.2f} 重叠修正t={t_adj:+5.2f}  "
                  f"alpha年化≈{diff.mean() * 244 * 100:+5.1f}%")
            results[(nm, N, H)] = (a, c, diff, t_adj)

    print("\n" + "=" * 92)
    print("分年度（超跌-距60日高 / N=10 H=5）")
    print("=" * 92)
    key = ("超跌-距60日高", 10, 5)
    if key in results:
        a, c, _, _ = results[key]
        nz = np.where(trade(mat, mat["dd60"], sig, 10, 5, dts) != 0)[0]
        yrs = np.array([dt.year for dt in dts[nz[0]:]])
        for y in range(2020, 2027):
            m = yrs == y
            if m.sum() < 60:
                continue
            sy = np.cumprod(1 + a[m])[-1] - 1
            cy = np.cumprod(1 + c[m])[-1] - 1
            print(f"  {y}  策略{sy * 100:+7.1f}%  随机{cy * 100:+7.1f}%  "
                  f"alpha{(sy - cy) * 100:+7.1f}pp  天数{m.sum()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
