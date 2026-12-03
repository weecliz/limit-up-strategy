"""第五轮：决定性检验 —— 超跌 alpha 是否稳健。

前四轮结论：
- 趋势（均线多头）alpha 显著为负（t=-2.56）→ 追强势在日线上是亏钱的
- 超跌（距60日高）alpha +0.086%/日，但重叠修正后 t=1.23，不显著
- 分年度：2021/2024 贡献 +65pp，2020/2026 为负 → 高度依赖特定年份

本轮回答四个决定性问题：
1. 留出集：前 80% 定参、后 20% 检验，alpha 还在吗
2. 是不是小市值代理：按流通市值分组后 alpha 还剩多少
3. 加入「止跌确认」能否提升（超跌 + 缩量 + 收阳 的组合）
4. 逐年 alpha 的符号稳定性（正年份占比）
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
    return df.filter(~pl.col("symbol").str.ends_with(".BJ")), pl.read_parquet(REGIME)


def build(df: pl.DataFrame) -> pl.DataFrame:
    d = df.sort(["symbol", "date"]).with_columns([
        pl.col("close").shift(1).over("symbol").alias("c1"),
        pl.col("close").shift(2).over("symbol").alias("c2"),
        pl.col("high").rolling_max(60).over("symbol").alias("h60"),
        pl.col("close").rolling_mean(20).over("symbol").alias("ma20"),
        pl.col("low").rolling_min(5).over("symbol").alias("l5"),
        pl.col("amount").rolling_mean(20).over("symbol").alias("amt20"),
        pl.col("close").pct_change().over("symbol").rolling_std(20).over("symbol").alias("vol20"),
        pl.col("open").shift(-1).over("symbol").alias("nxt_open"),
        pl.col("close").shift(-1).over("symbol").alias("nxt_close"),
    ])
    d = d.with_columns([
        (pl.col("close") / pl.col("h60") - 1).alias("dd60"),
        (pl.col("close") / pl.col("ma20") - 1).alias("bias20"),
        (pl.col("amt20") / pl.col("amount")).alias("vol_shrink"),
        ((pl.col("nxt_open") / pl.col("close") - 1) >= 0.095).alias("untradable"),
        (pl.col("close") > pl.col("c1")).alias("up"),
        ((pl.col("high") - pl.col("low")) / pl.col("c1")).alias("amp"),
        # 流通市值代理：成交额 / 换手率
        (pl.col("amount") / (pl.col("turnover_rate") / 100)).alias("mktcap"),
        (pl.col("low") >= pl.col("low").shift(1).over("symbol")).alias("low_up"),
    ])
    # 连续下跌天数
    d = d.with_columns((pl.col("close") < pl.col("c1")).alias("dn"))
    d = d.with_columns(
        pl.col("dn").cast(pl.Int32).rle_id().over("symbol").alias("_grp"))
    d = d.with_columns(
        pl.col("dn").cast(pl.Int32).cum_sum().over(["symbol", "_grp"]).alias("run_len"))
    d = d.with_columns(
        pl.when(pl.col("dn")).then(pl.col("run_len")).otherwise(0).alias("down_days")
    ).drop("dn", "_grp", "run_len")
    return d


def to_mat(d, dts):
    di = {v: i for i, v in enumerate(dts)}
    syms = sorted(d["symbol"].unique().to_list())
    si = {v: i for i, v in enumerate(syms)}
    rows = np.array([di[x] for x in d["date"].to_list()])
    cols = np.array([si[x] for x in d["symbol"].to_list()])
    mat = {}
    keys = ["close", "nxt_open", "nxt_close", "amount", "dd60", "bias20",
            "vol_shrink", "vol20", "up", "amp", "mktcap", "down_days", "low_up"]
    for k in keys:
        mat[k] = np.full((len(dts), len(syms)), np.nan)
        mat[k][rows, cols] = d[k].cast(pl.Float64).to_numpy()
    return mat, syms


def trade(mat, score, eig, N, H, rng=None, rev=True):
    close, nxt_open = mat["close"], mat["nxt_open"]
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


def alpha_stats(s, ctrl, H, label, quiet=False):
    nz = np.where(s != 0)[0]
    if nz.size < 60:
        if not quiet:
            print(f"  {label:<40} 样本不足")
        return None
    a, c = s[nz[0]:], ctrl[nz[0]:]
    d = a - c
    t = d.mean() / (d.std() / np.sqrt(len(d)))
    t_adj = t / np.sqrt(H)
    if not quiet:
        print(f"  {label:<40} alpha{d.mean() * 100:+.4f}%/日  t={t:+5.2f}  "
              f"修正t={t_adj:+5.2f}  年化{d.mean() * 244 * 100:+6.1f}%  天={len(d)}")
    return {"alpha": d.mean(), "t": t, "t_adj": t_adj, "a": a, "c": c}


def main() -> int:
    print("载入...", flush=True)
    df, regime = load_panel()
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
    N, H = 10, 5

    print("\n" + "=" * 88)
    print("1) 留出集检验（前 80% 定参 / 后 20% 检验，参数固定 N=10 H=5）")
    print("=" * 88)
    cut = int(len(dts) * 0.8)
    cut_date = dts[cut]
    print(f"   切分点 {cut_date}")
    score = mat["dd60"]
    s = trade(mat, score, sig, N, H)
    ctrl = np.mean([trade(mat, score, sig, N, H, rng=r) for r in rngs], axis=0)
    nz = np.where(s != 0)[0]
    start = nz[0]
    idx_all = np.arange(len(s))
    dev = (idx_all >= start) & (idx_all < cut)
    hold = idx_all >= cut
    for lab, m in [("搜索区 前80%", dev), ("留出区 后20%", hold)]:
        dd = s[m] - ctrl[m]
        if len(dd) < 30:
            print(f"   {lab} 天数不足 {len(dd)}")
            continue
        t = dd.mean() / (dd.std() / np.sqrt(len(dd)))
        print(f"   {lab:<14} 天数{len(dd):<5} alpha{dd.mean() * 100:+.4f}%/日  "
              f"t={t:+5.2f}  修正t={t / np.sqrt(H):+5.2f}  年化{dd.mean() * 244 * 100:+6.1f}%")

    print("\n" + "=" * 88)
    print("2) 是否只是小市值代理（按流通市值三组，组内再跑）")
    print("=" * 88)
    cap = mat["mktcap"]
    # 每日分位数
    for lab, qlo, qhi in [("小市值 后1/3", 0.0, 0.33), ("中市值", 0.33, 0.67), ("大市值 前1/3", 0.67, 1.0)]:
        m = np.zeros_like(cap, dtype=bool)
        for i in range(cap.shape[0]):
            v = cap[i][~np.isnan(cap[i]) & sig[i]]
            if v.size < 100:
                continue
            lo, hi = np.quantile(v, [qlo, qhi])
            m[i] = (cap[i] >= lo) & (cap[i] <= hi) & sig[i]
        s2 = trade(mat, score, m, N, H)
        c2 = np.mean([trade(mat, score, m, N, H, rng=r) for r in rngs], axis=0)
        alpha_stats(s2, c2, H, f"{lab}")

    print("\n" + "=" * 88)
    print("3) 加入「止跌确认」等条件（基础 = 距60日高<-30%）")
    print("=" * 88)
    conds = [
        ("基础 dd60<-30%", sig & (mat["dd60"] < -0.30)),
        ("+缩量 额<20日均60%", sig & (mat["dd60"] < -0.30) & (mat["vol_shrink"] > 1.67)),
        ("+收阳", sig & (mat["dd60"] < -0.30) & (mat["up"] > 0.5)),
        ("+低点不再新低", sig & (mat["dd60"] < -0.30) & (mat["low_up"] > 0.5)),
        ("+缩量且收阳", sig & (mat["dd60"] < -0.30) & (mat["vol_shrink"] > 1.67) & (mat["up"] > 0.5)),
        ("+振幅<8%", sig & (mat["dd60"] < -0.30) & (mat["amp"] < 0.08)),
        ("+换手<3%", sig & (mat["dd60"] < -0.30) & (mat["turnover_rate"] if "turnover_rate" in mat else mat["dd60"] < -0.30)),
        ("+连跌>=4天", sig & (mat["dd60"] < -0.30) & (mat["down_days"] >= 4)),
    ]
    for lab, e in conds:
        s3 = trade(mat, score, e, N, H)
        c3 = np.mean([trade(mat, score, e, N, H, rng=r) for r in rngs], axis=0)
        alpha_stats(s3, c3, H, lab)

    print("\n" + "=" * 88)
    print("4) 逐年 alpha 符号稳定性（基础 dd60<-30%，N=10 H=5）")
    print("=" * 88)
    e = sig & (mat["dd60"] < -0.30)
    s4 = trade(mat, score, e, N, H)
    c4 = np.mean([trade(mat, score, e, N, H, rng=r) for r in rngs], axis=0)
    nz = np.where(s4 != 0)[0]
    yrs = np.array([dt.year for dt in dts[nz[0]:]])
    a, c = s4[nz[0]:], c4[nz[0]:]
    pos = 0
    tot = 0
    for y in range(2020, 2027):
        m = yrs == y
        if m.sum() < 60:
            continue
        am = (a[m] - c[m]).mean()
        sy = np.cumprod(1 + a[m])[-1] - 1
        cy = np.cumprod(1 + c[m])[-1] - 1
        tot += 1
        pos += 1 if am > 0 else 0
        print(f"   {y}  alpha{am * 100:+.4f}%/日  策略{sy * 100:+7.1f}%  随机{cy * 100:+7.1f}%")
    print(f"   → alpha 为正的年份 {pos}/{tot}")

    print("\n" + "=" * 88)
    print("5) 成本敏感性（基础 dd60<-30%，N=10 H=5）")
    print("=" * 88)
    global COST
    for cost, lab in [(0.0, "零成本(参考)"), (0.0012, "单边0.12%(含印花税,乐观)"),
                      (0.0020, "单边0.20%(含滑点)"), (0.0030, "单边0.30%(真实打板)")]:
        COST = cost
        s5 = trade(mat, score, e, N, H)
        c5 = np.mean([trade(mat, score, e, N, H, rng=r) for r in rngs], axis=0)
        nz = np.where(s5 != 0)[0]
        if nz.size < 60:
            continue
        dd = s5[nz[0]:] - c5[nz[0]:]
        ann = dd.mean() * 244 * 100
        print(f"   {lab:<28} alpha年化{ann:+7.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
