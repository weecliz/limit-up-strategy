"""维度内部权重：D4（位置）与 D5（股性）的成分实测与重定权。

为什么单独做
------------
``config.DIM_INNER`` 只给了 D3、D5 的先验内部权重，**D4 没有**——代码里 D4
走等权（``dimension_scores`` 的 z 均值）。而 D4 是全样本里唯一 NW t>3 的
维度（+0.0169，t=3.68），其 5 个成分的方向与强度差异很大，等权未必最优。

本脚本对 D4/D5 做三件事：
1. 逐成分算 IC 与 Newey-West t，看哪些成分在拖后腿；
2. 比较「等权 / IC 加权 / 逐成分剔除」三种内部方案；
3. 用步进（之前年份定权、当年检验）验证内部权重是否稳定。

方向沿用 ``scripts/factor_direction.py`` 的实测结论（``DIR_FIX``），
U 形用修正后的「两端好」通道。**不改 config，只出对比表。**

产物：``reports/dim_inner.csv``
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from limitup import config as C  # noqa: E402
from limitup import evaluate as ev  # noqa: E402
from limitup import factors as fx  # noqa: E402
from limitup import normalize as nz  # noqa: E402

PANEL = f"{C.REPORTS}/_weight_panel.parquet"
LABEL = "L_tradable"
OUT = f"{C.REPORTS}/dim_inner.csv"

D4 = ["F17", "F18a", "F18b", "F19", "F20"]
D5 = ["F21", "F22", "F23"]
DIMS = ["D2_turn", "D3_sector", "D4_position", "D5_character"]
DIR_FIX = {"F09": +1, "F10": 0, "F11": +1, "F13": -1, "F15": -1, "F16": +1,
           "F17": -1, "F18a": -1, "F18b": +1, "F19": +1, "F20": +1,
           "F21": +1, "F22": +1, "F23": -1}


def load() -> pl.DataFrame:
    p = pl.read_parquet(PANEL)
    eps = C.PRICE_EPS
    p = p.with_columns(
        ~((pl.col("open_1") >= pl.col("limit_px_1") - eps)
          & (pl.col("low_1") >= pl.col("limit_px_1") - eps)).alias("_buy"))
    return p.filter(pl.col("_buy") & pl.col(LABEL).is_not_null()
                    & pl.col("gap").is_not_null())


def z_both_ends(v: np.ndarray) -> np.ndarray:
    """U 形真义：两端好、中间差。``z = 2*max(p,1-p) - 1``。"""
    v = np.asarray(v, dtype=float)
    out = np.full(v.shape, np.nan)
    idx = np.isfinite(v)
    n = int(idx.sum())
    if n < 2:
        return out
    vals = v[idx]
    order = np.argsort(vals, kind="mergesort")
    r = np.empty(n, dtype=float)
    r[order] = np.arange(1, n + 1)
    uniq, inv, cnt = np.unique(vals, return_inverse=True, return_counts=True)
    s = np.zeros(len(uniq))
    np.add.at(s, inv, r)
    r = (s / cnt)[inv]
    pp = (r + 0.5) / (n + 1)
    out[idx] = 2 * np.maximum(pp, 1 - pp) - 1
    return out


def build_z(p: pl.DataFrame, factors: list[str]) -> pl.DataFrame:
    """逐日截面 z（用实测方向）。"""
    parts = []
    for g in p.partition_by("_ds", as_dict=True).values():
        cols = {}
        for f in factors:
            if f not in g.columns:
                continue
            arr = g[f].cast(pl.Float64).to_numpy()
            d = DIR_FIX.get(f, +1)
            cols[f"z_{f}"] = z_both_ends(arr) if d == 0 else nz.z_from_rank(arr, d)
        parts.append(pl.concat([g, pl.DataFrame(cols).with_columns(
            pl.all().fill_nan(None))], how="horizontal"))
    return pl.concat(parts, how="diagonal_relaxed")


def combine(df: pl.DataFrame, comps: list[str], w: dict[str, float],
            name: str) -> pl.DataFrame:
    """按内部权重合成一个维度列（缺失自动重归一）。"""
    num = den = None
    for f in comps:
        c = f"z_{f}"
        if c not in df.columns:
            continue
        wf = w.get(f, 0.0)
        if wf <= 0:
            continue
        t = pl.col(c).fill_null(0.0) * wf
        m = pl.col(c).is_not_null().cast(pl.Float64) * wf
        num = t if num is None else num + t
        den = m if den is None else den + m
    if num is None:
        return df.with_columns(pl.lit(None, dtype=pl.Float64).alias(name))
    return df.with_columns((num / den).alias(name))


def nw_t(x: np.ndarray, lag: int = C.NW_LAG) -> float:
    x = x[np.isfinite(x)]
    n = x.size
    if n < 5:
        return float("nan")
    mu = x.mean()
    e = x - mu
    var = float((e ** 2).sum() / n)
    for l in range(1, min(lag, n - 1) + 1):
        var += 2 * (1 - l / (lag + 1)) * float((e[l:] * e[:-l]).sum() / n)
    return mu / np.sqrt(var / n) if var > 0 else float("nan")


def ic_seq(df: pl.DataFrame, col: str) -> np.ndarray:
    ics = []
    for g in df.filter(pl.col(col).is_not_null()).partition_by("_ds",
                                                              as_dict=True).values():
        if g.height < 10:
            continue
        v = ev.spearman(g[col].cast(pl.Float64).to_numpy(),
                        g[LABEL].cast(pl.Float64).to_numpy())
        if np.isfinite(v):
            ics.append(v)
    return np.array(ics)


def main() -> None:
    p = load()
    factors = [f for f in fx.FACTOR_DESC if f in p.columns]
    z = build_z(p, factors)
    print(f"样本 {z.height} 条 / {z['_ds'].n_unique()} 天")

    rows = []
    print("\n=== D4 / D5 逐成分 IC（实测方向归一化后）===")
    for grp, comps in (("D4", D4), ("D5", D5)):
        for f in comps:
            c = f"z_{f}"
            if c not in z.columns:
                continue
            s = ic_seq(z, c)
            if not s.size:
                continue
            rows.append({"维度": grp, "成分": f,
                         "说明": fx.FACTOR_DESC.get(f, f),
                         "方案": "成分", "权重": None,
                         "IC": round(float(s.mean()), 4),
                         "NW_t": round(nw_t(s), 2),
                         "IC胜率%": round(float((s > 0).mean() * 100), 1),
                         "有效天数": int(s.size)})
            print(f"  {grp} {f:5s} IC={s.mean():+.4f} t={nw_t(s):+5.2f} "
                  f"胜率={((s > 0).mean() * 100):4.1f}%  "
                  f"{fx.FACTOR_DESC.get(f, '')}")

    # 三种内部方案
    print("\n=== 内部方案对比（维度自身 IC）===")
    for grp, comps in (("D4", D4), ("D5", D5)):
        avail = [f for f in comps if f"z_{f}" in z.columns]
        eq = {f: 1.0 for f in avail}
        icw = {}
        for f in avail:
            s = ic_seq(z, f"z_{f}")
            icw[f] = max(float(s.mean()), 0.0) if s.size else 0.0
        tot = sum(icw.values())
        icw = {f: v / tot for f, v in icw.items()} if tot > 0 else eq
        others = {
            "等权": eq,
            "IC加权": icw,
            "仅最强": {max(avail, key=lambda f: icw[f]): 1.0},
        }
        for name, w in others.items():
            zz = combine(z, avail, w, f"_{grp}")
            s = ic_seq(zz, f"_{grp}")
            rows.append({"维度": grp, "成分": "全部", "说明": "",
                         "方案": name,
                         "权重": " / ".join(f"{k}={v:.2f}" for k, v in w.items()),
                         "IC": round(float(s.mean()), 4),
                         "NW_t": round(nw_t(s), 2),
                         "IC胜率%": round(float((s > 0).mean() * 100), 1),
                         "有效天数": int(s.size)})
            print(f"  {grp} {name:6s} IC={s.mean():+.4f} t={nw_t(s):+5.2f}  "
                  + " ".join(f"{k}={v:.2f}" for k, v in w.items()))

    # 步进：内部权重按之前年份 IC 定，看是否稳定
    print("\n=== 步进验证（内部权重按 <年 的数据定）===")
    for grp, comps in (("D4", D4), ("D5", D5)):
        avail = [f for f in comps if f"z_{f}" in z.columns]
        for y in range(2022, 2027):
            tr = z.filter(pl.col("date").dt.year() < y)
            if tr.height < 5000:
                continue
            w = {}
            for f in avail:
                s = ic_seq(tr, f"z_{f}")
                w[f] = max(float(s.mean()), 0.0) if s.size else 0.0
            tot = sum(w.values())
            if tot <= 0:
                continue
            w = {f: v / tot for f, v in w.items()}
            w = {f: v for f, v in w.items() if v > 0.02}
            tot = sum(w.values())
            w = {f: v / tot for f, v in w.items()}
            zz = combine(z, avail, w, f"_{grp}")
            s = ic_seq(zz, f"_{grp}")
            rows.append({"维度": grp, "成分": "全部", "说明": f"{y} 检验",
                         "方案": f"步进@{y}",
                         "权重": " / ".join(f"{k}={v:.2f}" for k, v in w.items()),
                         "IC": round(float(s.mean()), 4),
                         "NW_t": round(nw_t(s), 2),
                         "IC胜率%": round(float((s > 0).mean() * 100), 1),
                         "有效天数": int(s.size)})
            print(f"  {grp} {y} IC={s.mean():+.4f} t={nw_t(s):+5.2f}  "
                  + " ".join(f"{k}={v:.2f}" for k, v in w.items()))

    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(OUT)
    print(f"\n写入 {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
