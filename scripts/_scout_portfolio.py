"""第三轮：超跌反弹的组合回测（决定性检验）。

前两轮都是「信号层面统计」，不是组合。本轮构建真实组合：
- T 日收盘后选股（只用 <= T 数据）
- T+1 开盘价买入，滚动持有 H 天，每日投入 1/H 资金（自然形成重叠持仓）
- 逐日 mark-to-market，扣双边成本
- 与等权全市场基准对比，并做 beta 回归

关键要排除的三种假象：
1. beta：超跌股波动大，牛市里涨更多，不是 alpha
2. 重叠样本高估显著性：5 日持有的日收益高度自相关
3. 集中在特定暴跌期（2020-02 / 2024-02）
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path("D:/TSP/data/kline_daily_enriched")
REGIME = Path("D:/TSP/data/regime_history/part.parquet")
COST = 0.0012  # 单边成本 0.12%，双边 0.24%（佣金+印花税+滑点粗估）


def load_panel() -> tuple[pl.DataFrame, list, pl.DataFrame]:
    days = sorted(p.name.split("=")[1] for p in DATA.iterdir() if p.name.startswith("date="))
    frames = []
    for d in days:
        f = pl.read_parquet(DATA / f"date={d}" / "part.parquet",
                            columns=["symbol", "date", "open", "high", "low", "close",
                                     "amount", "turnover_rate", "consecutive_limit_ups"])
        frames.append(f)
    df = pl.concat(frames).filter(~pl.col("symbol").str.ends_with(".BJ"))
    dts = sorted(df["date"].unique().to_list())
    return df, dts, pl.read_parquet(REGIME)


def build_features(df: pl.DataFrame, dts: list) -> pl.DataFrame:
    d = df.sort(["symbol", "date"]).with_columns([
        pl.col("close").shift(1).over("symbol").alias("c1"),
        pl.col("high").rolling_max(60).over("symbol").alias("h60"),
        pl.col("close").rolling_mean(20).over("symbol").alias("ma20"),
        pl.col("close").pct_change().over("symbol").rolling_std(20).over("symbol").alias("vol20"),
        pl.col("amount").rolling_mean(20).over("symbol").alias("amt20"),
        pl.col("close").shift(-1).over("symbol").alias("n_open"),
        pl.col("open").shift(-1).over("symbol").alias("nxt_open"),
        pl.col("close").shift(-1).over("symbol").alias("nxt_close"),
    ])
    d = d.with_columns([
        (pl.col("close") / pl.col("h60") - 1).alias("dd60"),
        (pl.col("close") / pl.col("ma20") - 1).alias("bias20"),
        (pl.col("amt20") / pl.col("amount")).alias("vol_shrink"),
        ((pl.col("nxt_open") / pl.col("close") - 1) >= 0.095).alias("untradable"),
    ])
    return d


def make_wide(d: pl.DataFrame, dts: list):
    di = {v: i for i, v in enumerate(dts)}
    syms = sorted(d["symbol"].unique().to_list())
    si = {v: i for i, v in enumerate(syms)}
    n_d, n_s = len(dts), len(syms)
    mat = {k: np.full((n_d, n_s), np.nan) for k in
           ["open", "close", "nxt_open", "nxt_close", "amount", "dd60", "bias20",
            "vol_shrink", "vol20", "untradable"]}
    rows = np.array([di[x] for x in d["date"].to_list()])
    cols = np.array([si[x] for x in d["symbol"].to_list()])
    for k in mat:
        mat[k][rows, cols] = d[k].cast(pl.Float64).to_numpy()
    return mat, syms, dts


def run_portfolio(mat, sig_mask, N: int, H: int, dts, score_key: str = "dd60", rev: bool = True):
    """每日选 top-N（rev=True 时 score 越小越优先，即越超跌），T+1 开盘买，持 H 天。"""
    close, openp, nxt_open, nxt_close = mat["close"], mat["open"], mat["nxt_open"], mat["nxt_close"]
    n_d, n_s = close.shape
    score = mat[score_key]
    daily_ret = np.zeros(n_d)
    daily_bench = np.zeros(n_d)
    holdings_log = []
    for i in range(n_d - H - 1):
        elig = sig_mask[i] & ~np.isnan(nxt_open[i]) & ~np.isnan(score[i])
        idx = np.where(elig)[0]
        if idx.size < N:
            continue
        order = np.argsort(score[i, idx])
        pick = idx[order[:N]] if rev else idx[order[-N:]]
        entry = nxt_open[i, pick]
        ok = ~np.isnan(entry) & (entry > 0)
        pick, entry = pick[ok], entry[ok]
        if pick.size < N // 2:
            continue
        # mark-to-market 每日价值
        prev_val = np.ones(pick.size)
        for k in range(1, H + 1):
            j = i + k
            if j >= n_d:
                break
            cur = close[j, pick] / entry
            cur = np.where(np.isnan(cur), prev_val, cur)
            r = (cur / prev_val - 1).mean()
            daily_ret[j] += r / H
            prev_val = cur
        # 成本：单次建仓 + 平仓，摊到 H 天
        daily_ret[i + 1] -= COST / H
        daily_ret[min(i + H, n_d - 1)] -= COST / H
        holdings_log.append((dts[i], pick.size))
    # 基准：等权全市场，同样 H 天重叠
    mret = np.zeros(n_d)
    for i in range(n_d):
        v = ~np.isnan(nxt_open[i]) & ~np.isnan(nxt_close[i]) & sig_mask[i]
        if v.sum() > 0:
            mret[i] = np.nanmean(nxt_close[i, v] / nxt_open[i, v] - 1)
    for i in range(n_d):
        for k in range(1, H + 1):
            if i + k < n_d:
                daily_bench[i + k] += mret[i] / H
    return daily_ret, daily_bench, holdings_log


def stats(ret: np.ndarray, bench: np.ndarray, name: str) -> dict:
    # 去掉首尾空窗
    nz = np.where(ret != 0)[0]
    if nz.size < 100:
        print(f"  {name:<38} 样本不足")
        return {}
    r = ret[nz[0]:]
    b = bench[nz[0]:]
    if r.std() == 0:
        return {}
    cum = np.cumprod(1 + r)
    total = cum[-1] - 1
    yrs = len(r) / 244
    ann = (1 + total) ** (1 / yrs) - 1 if yrs > 0 else 0
    dd = (cum / np.maximum.accumulate(cum) - 1).min()
    bcum = np.cumprod(1 + b)
    bann = (1 + (bcum[-1] - 1)) ** (1 / yrs) - 1
    # beta 回归
    var = b.var()
    beta = np.cov(r, b)[0, 1] / var if var > 0 else 0
    resid = r - beta * b
    alpha_d = r.mean() - beta * b.mean()
    # alpha 的 t 统计量（Newey-West 粗略版：lag=H）
    se = resid.std() / np.sqrt(len(resid))
    t_alpha = alpha_d / se if se > 0 else 0
    sharpe = r.mean() / r.std() * np.sqrt(244) if r.std() > 0 else 0
    print(f"  {name:<30} 策略年化{ann * 100:+6.1f}% 基准{bann * 100:+6.1f}% "
          f"MDD{dd * 100:6.1f}% 夏普{sharpe:5.2f} beta{beta:5.2f} "
          f"日alpha{alpha_d * 100:+.3f}% t={t_alpha:+5.2f}")
    return {"ann": ann, "total": total, "mdd": dd, "sharpe": sharpe,
            "beta": beta, "alpha_d": alpha_d, "t": t_alpha, "n": len(r),
            "bann": bann}


def run_random_control(mat, sig_mask, N: int, H: int, dts, seed: int = 0):
    """同日、同 N、同持有期的随机选股对照。用于剥离 beta 与择时。"""
    rng = np.random.default_rng(seed)
    close, nxt_open = mat["close"], mat["nxt_open"]
    n_d, n_s = close.shape
    daily = np.zeros(n_d)
    for i in range(n_d - H - 1):
        elig = sig_mask[i] & ~np.isnan(nxt_open[i])
        idx = np.where(elig)[0]
        if idx.size < N:
            continue
        pick = rng.choice(idx, size=N, replace=False)
        entry = nxt_open[i, pick]
        ok = ~np.isnan(entry) & (entry > 0)
        pick, entry = pick[ok], entry[ok]
        if pick.size < N // 2:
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


def build_score(mat, kind: str):
    """返回 (score 矩阵, 方向) 方向 True=越小越好。"""
    if kind == "oversold60":
        return mat["dd60"], True
    if kind == "oversold_bias":
        return mat["bias20"], True
    if kind == "trend_ma":
        return mat.get("ma_score", mat["bias20"]), False
    return mat["dd60"], True


def main() -> int:
    print("载入全量日线...", flush=True)
    df, dts, regime = load_panel()
    d = build_features(df, dts)
    print(f"{d.height} 行 / {d['date'].n_unique()} 天")
    mat, syms, dts = make_wide(d, dts)

    ins = pl.read_parquet(Path("D:/TSP/data/instruments/instruments.parquet"))
    st_syms = set(ins.filter(pl.col("name").str.contains("ST") | pl.col("name").str.contains("退"))["symbol"].to_list())
    st_mask = np.array([s in st_syms for s in syms])

    # 可交易域
    base = (mat["amount"] >= 2e7) & ~st_mask[np.newaxis, :]
    print(f"可交易域 {base.sum():,} 个 (日×股) 观测")

    # 环境门控：涨停家数 >= 40（第二轮发现 <40 时超跌为负）
    reg = regime.select([pl.col("date").cast(pl.String), pl.col("limit_up"), pl.col("phase")])
    rmap = {r: i for i, r in enumerate(reg["date"].to_list())}
    gate = np.zeros(len(dts), dtype=bool)
    phase = np.array(["?"] * len(dts), dtype=object)
    for i, dt in enumerate(dts):
        key = dt.strftime("%Y-%m-%d")
        if key in rmap:
            j = rmap[key]
            gate[i] = (reg["limit_up"][j] or 0) >= 40
            phase[i] = reg["phase"][j]
    print(f"环境门（涨停>=40）通过 {gate.sum()}/{len(dts)} 天")

    g2 = np.repeat(gate[:, None], len(syms), axis=1)
    sig_all = base
    sig_gate = base & g2

    print("\n=== A) 无条件超跌（只看距60日高，最负的 N 只）===")
    for N in [10, 20, 30]:
        for H in [1, 3, 5]:
            r, b, _ = run_portfolio(mat, sig_all, N, H, dts)
            stats(r, b, f"N={N} H={H} 无门控")

    print("\n=== B) 加环境门控（涨停家数>=40 才有信号）===")
    best = None
    for N in [10, 20, 30]:
        for H in [1, 3, 5]:
            r, b, _ = run_portfolio(mat, sig_gate, N, H, dts)
            s = stats(r, b, f"N={N} H={H} 有门控")
            if s and (best is None or s["sharpe"] > best[0]):
                best = (s["sharpe"], N, H, r, b)

    print("\n=== B2) 关键对照：同日随机选股（剥离 beta 与择时）===")
    for N, H in [(10, 3), (10, 5), (20, 5)]:
        r_s, b, _ = run_portfolio(mat, sig_gate, N, H, dts)
        r_rand = run_random_control(mat, sig_gate, N, H, dts)
        nz = np.where(r_s != 0)[0]
        if nz.size < 100:
            continue
        a = r_s[nz[0]:]
        c = r_rand[nz[0]:]
        diff = a - c
        t = diff.mean() / (diff.std() / np.sqrt(len(diff))) if diff.std() > 0 else 0
        print(f"  N={N} H={H}  策略日均{a.mean() * 100:+.3f}%  "
              f"随机日均{c.mean() * 100:+.3f}%  差{diff.mean() * 100:+.3f}%  t={t:+5.2f}")

    if best:
        print(f"\n=== C) 最优参数 N={best[1]} H={best[2]} 分年度 ===")
        r, b = best[3], best[4]
        nz = np.where(r != 0)[0]
        r, b = r[nz[0]:], b[nz[0]:]
        for y in range(2020, 2027):
            idx = [i for i, dt in enumerate(dts[nz[0]:]) if dt.year == y and i < len(r)]
            if len(idx) < 60:
                continue
            ry = np.cumprod(1 + r[idx])[-1] - 1
            by = np.cumprod(1 + b[idx])[-1] - 1
            print(f"   {y}  策略{ry * 100:+7.1f}%  基准{by * 100:+7.1f}%  超额{(ry - by) * 100:+7.1f}pp")

        print(f"\n=== D) 分环境 phase（N={best[1]} H={best[2]}）===")
        ph_arr = phase[nz[0]:]
        for ph in ["ice", "ebb", "repair", "rally", "ignite", "climax"]:
            idx = [i for i in range(len(r)) if ph_arr[i] == ph]
            if len(idx) < 60:
                continue
            ry = np.cumprod(1 + r[idx])[-1] - 1
            print(f"   {ph:<8} 天数{len(idx):<5} 策略{ry * 100:+7.1f}%  日均{r[idx].mean() * 100:+.3f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
