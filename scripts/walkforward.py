"""步进式（walk-forward）权重验证：每年只用**之前**的数据定权重，当年检验。

为什么必须这么做
----------------
``scripts/direction_fix.py`` 的 V0→V4 是**样本内**比较，权重本身也从全样本
IC 推出来。样本内改善 0.36pp 可能只是拟合噪声。本脚本按年推进：

    2019–2020 定参 → 2021 检验
    2019–2021 定参 → 2022 检验
    ...

任一年只要「权重在训练段最优、在检验段反而变差」，就说明权重不可靠。

同时给出**显著性**：把 TopK 组合的逐日净收益与「同日全池等权」做配对差，
用 Newey-West t 检验。打板是右偏分布，均值差为正但 t 值很小的情形很常见，
必须报 t 值而不是只报均值。

产物：``reports/walkforward.csv``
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
OUT = f"{C.REPORTS}/walkforward.csv"

DIMS = ["D2_turn", "D3_sector", "D4_position", "D5_character"]
CAL_YEARS = (2019, 2020, 2021, 2022, 2023, 2024)


def load() -> pl.DataFrame:
    p = pl.read_parquet(PANEL)
    eps = C.PRICE_EPS
    p = p.with_columns(
        ~((pl.col("open_1") >= pl.col("limit_px_1") - eps)
          & (pl.col("low_1") >= pl.col("limit_px_1") - eps)).alias("_buy"))
    p = p.filter(pl.col("_buy") & pl.col(LABEL).is_not_null() & pl.col("gap").is_not_null())
    p = p.filter(
        (pl.col("gap").abs() <= C.GAP_CAP)
        & (pl.col("gap").rank("average").over("_ds")
           / pl.len().over("_ds") >= C.GAP_Q_LOW)
        & (pl.col("gap").rank("average").over("_ds")
           / pl.len().over("_ds") <= C.GAP_Q_HIGH))
    return fix_directions(p)


# 面板里的 F/D 列是**旧方向**归一化的产物（F09/F10/F11 走了 U 形通道，
# F20/F18a 方向写反）。这里按实测方向重算，否则步进验证测的是错的东西。
DIR_FIX = {"F09": +1, "F10": +1, "F11": +1, "F13": -1, "F15": -1, "F16": +1,
           "F17": -1, "F18a": -1, "F18b": +1, "F19": +1, "F20": +1,
           "F21": +1, "F22": +1, "F23": -1}
INNER = {"D3_sector": {"F13": 0.35, "F14": 0.30, "F15": 0.20, "F16": 0.15},
         "D5_character": {"F21": 0.30, "F22": 0.45, "F23": 0.25}}


def fix_directions(p: pl.DataFrame) -> pl.DataFrame:
    """按实测方向重算 z 与维度分（D4/D5 等权，D3 用 DIM_INNER）。"""
    parts = []
    for g in p.partition_by("_ds", as_dict=True).values():
        cols = {}
        for f, d in DIR_FIX.items():
            if f not in g.columns:
                continue
            cols[f"z_{f}"] = nz.z_from_rank(g[f].cast(pl.Float64).to_numpy(), d)
        parts.append(pl.concat([g, pl.DataFrame(cols).with_columns(
            pl.all().fill_nan(None))], how="horizontal"))
    z = pl.concat(parts, how="diagonal_relaxed")
    out = {}
    for dim, comps in fx.DIM_FACTORS.items():
        w = INNER.get(dim)
        avail = [f"z_{f}" for f in comps if f"z_{f}" in z.columns]
        if not avail:
            continue
        num = den = None
        for c in avail:
            wc = w.get(c[2:], 1.0) if w else 1.0
            t = pl.col(c).fill_null(0.0) * wc
            m = pl.col(c).is_not_null().cast(pl.Float64) * wc
            num = t if num is None else num + t
            den = m if den is None else den + m
        out[dim] = num / den
    return z.with_columns([v.alias(k) for k, v in out.items()])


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


def ic_mean(df: pl.DataFrame, col: str) -> float:
    if col not in df.columns:
        return 0.0
    ics = []
    for g in df.filter(pl.col(col).is_not_null()).partition_by("_ds",
                                                              as_dict=True).values():
        if g.height < 10:
            continue
        v = ev.spearman(g[col].cast(pl.Float64).to_numpy(),
                        g[LABEL].cast(pl.Float64).to_numpy())
        if np.isfinite(v):
            ics.append(v)
    return float(np.mean(ics)) if ics else 0.0


def topk_day(df: pl.DataFrame, w: dict, k: int = 5) -> pl.DataFrame:
    """逐日 TopK 的当日净收益序列（与同日全池均值对照）。"""
    ww = {d: v for d, v in w.items() if d in df.columns and v > 0}
    num = den = None
    for d, wd in ww.items():
        t = pl.col(d).fill_null(0.0) * wd
        m = pl.col(d).is_not_null().cast(pl.Float64) * wd
        num = t if num is None else num + t
        den = m if den is None else den + m
    if num is None:
        return pl.DataFrame()
    q = df.with_columns((num / den).alias("_s")).filter(pl.col("_s").is_not_null())
    top = (q.sort("_s", descending=True, nulls_last=True)
           .group_by("_ds", maintain_order=True).head(k))
    a = top.group_by("_ds").agg(pl.col(LABEL).mean().alias("top"))
    b = q.group_by("_ds").agg(pl.col(LABEL).mean().alias("pool"),
                              pl.len().alias("n"))
    return a.join(b, on="_ds")


def main() -> None:
    p = load()
    print(f"gap 带内可买样本 {p.height} 条 / {p['_ds'].n_unique()} 天")

    rows = []
    # 固定基准：先验权重 / 四维等权 / 全池等权
    for name, w in (("先验权重", {d: C.DIM_WEIGHTS[d] for d in DIMS}),
                    ("四维等权", {d: 1.0 for d in DIMS})):
        for seg, lo, hi in (("全样本", "2019", "2099"), ("2019-2024", "2019", "2024"),
                            ("2025+", "2025", "2099")):
            q = p.filter((pl.col("_ds") >= f"{lo}-01-01")
                         & (pl.col("_ds") < f"{hi}-01-01"))
            d = topk_day(q, w, k=5)
            if not d.height:
                continue
            r = (d["top"].to_numpy() - C.COST_ROUND_TRIP)
            diff = r - (d["pool"].to_numpy() - C.COST_ROUND_TRIP)
            rows.append({"方案": name, "区间": seg, "天数": int(d.height),
                         "net均值%": round(float(r.mean() * 100), 3),
                         "逐日胜率%": round(float((r > 0).mean() * 100), 1),
                         "vs全池差%": round(float(diff.mean() * 100), 3),
                         "vs全池NWt": round(nw_t(diff), 2)})

    # 步进：逐年用之前数据按维度 IC 定权
    for y in range(2021, 2027):
        tr = p.filter(pl.col("date").dt.year() < y)
        te = p.filter(pl.col("date").dt.year() == y)
        if tr.height < 5000 or te.height < 500:
            continue
        ics = {d: max(ic_mean(tr, d), 0.0) for d in DIMS}
        s = sum(ics.values())
        w = {d: v / s for d, v in ics.items()} if s > 0 else {d: 0.25 for d in DIMS}
        d_tr = topk_day(tr, w, k=5)
        d_te = topk_day(te, w, k=5)
        if not d_te.height:
            continue
        r_tr = d_tr["top"].to_numpy() - C.COST_ROUND_TRIP
        r_te = d_te["top"].to_numpy() - C.COST_ROUND_TRIP
        diff_te = r_te - (d_te["pool"].to_numpy() - C.COST_ROUND_TRIP)
        rows.append({
            "方案": f"步进@{y}（权重 IC 定于 <{y}）",
            "区间": f"{y} 检验",
            "天数": int(d_te.height),
            "net均值%": round(float(r_te.mean() * 100), 3),
            "逐日胜率%": round(float((r_te > 0).mean() * 100), 1),
            "vs全池差%": round(float(diff_te.mean() * 100), 3),
            "vs全池NWt": round(nw_t(diff_te), 2),
            "训练段net%": round(float(r_tr.mean() * 100), 3),
            "权重": " / ".join(f"{d[:2]}={w[d]:.2f}" for d in DIMS),
        })

    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(OUT)
    for r in t.iter_rows(named=True):
        print("  " + "  ".join(f"{k}={v}" for k, v in r.items() if v is not None))
    print(f"\n写入 {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
