"""12 天分钟窗口上的「方向修正」前后对照。

为什么不直接改 config 再跑
--------------------------
改 ``factors.FACTOR_DIR`` 会影响生产链路。本脚本在**不改仓库代码**的前提下
构造两套打分：现行方向 与 修正方向，在同一份窗口面板上对比，供决策。

覆盖范围
--------
窗口（2026-11-17~12-02）有分钟线，所以 **D1 封板维度也在里面**——这是全样本
日线口径做不到的部分。因此本脚本同时检验 D1 的 4 个成分方向。

D1 成分在 11 天窗口上的 IC_fix 全是负的（F01 −0.056 / F02 −0.161 /
F06 −0.088 / F07a +0.114），但只有 10 个有效截面，**不足以下结论**。
这里把「翻转 D1」作为独立选项单独列出，不混进主对照。

产物：``reports/window_compare.csv``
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
from limitup import report as rp  # noqa: E402

OUT = f"{C.REPORTS}/window_compare.csv"
DIMS = ["D1_seal", "D2_turn", "D3_sector", "D4_position", "D5_character"]

# 日线口径实测方向（全样本 1699 天，见 reports/20261202_权重回测验证.md）
DIR_FIX = {"F09": +1, "F10": +1, "F11": +1, "F13": -1, "F15": -1, "F16": +1,
           "F17": -1, "F18a": -1, "F18b": +1, "F19": +1, "F20": +1,
           "F21": +1, "F22": +1, "F23": -1}
# D1 成分：窗口 IC 全为负，但仅 10 截面 → 单独作为一个可选开关
D1_FLIP = {"F01": -1, "F02": -1, "F06": +1, "F07a": +1}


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


def rebuild_dims(p: pl.DataFrame, dirs: dict[str, int]) -> pl.DataFrame:
    """按给定方向重算**全部** z 与维度分。

    ``dirs`` 未点名的因子用 ``fx.FACTOR_DIR`` 的现行值（D1 成分即来自那里）。
    不这么做会留下 panel 里旧的 ``z_*``，新旧混在一起。
    """
    base = p.drop([c for c in p.columns if c.startswith("z_")])
    parts = []
    for g in base.partition_by("_ds", as_dict=True).values():
        cols = {}
        for f in fx.FACTOR_DIR:
            if f not in g.columns:
                continue
            d = dirs.get(f, fx.FACTOR_DIR[f])
            cols[f"z_{f}"] = nz.z_from_rank(g[f].cast(pl.Float64).to_numpy(), d)
        parts.append(pl.concat([g, pl.DataFrame(cols).with_columns(
            pl.all().fill_nan(None))], how="horizontal"))
    z = pl.concat(parts, how="diagonal_relaxed")

    out = {}
    for dim, comps in fx.DIM_FACTORS.items():
        avail = [f"z_{f}" for f in comps if f"z_{f}" in z.columns]
        if not avail:
            continue
        inner = C.DIM_INNER.get(dim)
        num = den = None
        for c in avail:
            w = inner.get(c[2:], 1.0) if inner else 1.0
            t = pl.col(c).fill_null(0.0) * w
            m = pl.col(c).is_not_null().cast(pl.Float64) * w
            num = t if num is None else num + t
            den = m if den is None else den + m
        out[dim] = num / den
    return z.with_columns([v.alias(k) for k, v in out.items()])


def score(p: pl.DataFrame, w: dict[str, float]) -> pl.DataFrame:
    ww = {d: v for d, v in w.items() if d in p.columns and v > 0}
    num = den = None
    for d, wd in ww.items():
        t = pl.col(d).fill_null(0.0) * wd
        m = pl.col(d).is_not_null().cast(pl.Float64) * wd
        num = t if num is None else num + t
        den = m if den is None else den + m
    return p.with_columns((num / den).alias("_s"))


def topk(p: pl.DataFrame, k: int, lab: str, gap_q: tuple[float, float]) -> dict:
    q = p.filter(
        (pl.col("gap").abs() <= C.GAP_CAP)
        & (pl.col("gap").rank("average").over("_ds")
           / pl.len().over("_ds") >= gap_q[0])
        & (pl.col("gap").rank("average").over("_ds")
           / pl.len().over("_ds") <= gap_q[1])
        & pl.col("_s").is_not_null() & pl.col(lab).is_not_null())
    if not q.height:
        return {"笔数": 0}
    t = (q.sort("_s", descending=True, nulls_last=True)
         .group_by("_ds", maintain_order=True).head(k))
    r = t[lab].to_numpy() - C.COST_ROUND_TRIP
    pool = q.group_by("_ds").agg(pl.col(lab).mean().alias("p")).sort("_ds")
    day = t.group_by("_ds").agg(pl.col(lab).mean().alias("d")).sort("_ds")
    j = day.join(pool, on="_ds")
    diff = j["d"].to_numpy() - j["p"].to_numpy()
    return {"笔数": int(r.size), "天数": int(day.height),
            "net均值%": round(float(r.mean() * 100), 3),
            "胜率%": round(float((r > 0).mean() * 100), 1),
            "vs池差%": round(float(diff.mean() * 100), 3),
            "vs池t": round(nw_t(diff), 2) if diff.size >= 5 else None}


def main() -> None:
    days = rp.usable_minute_days()
    print(f"窗口 {len(days)} 天：{days[0]} ~ {days[-1]}")
    R = rp.build(days, verbose=False)
    # build 会带上 lookback（270 天）一起算因子，但**分钟因子只在 days 里有值**。
    # 不裁掉 lookback 的话，对比会被 270 个 D1 全缺失的日子淹没。
    lo, hi = str(days[0]), str(days[-1])
    p = R["scored"].filter(
        pl.col("is_sealed")
        & (pl.col("_ds").cast(pl.Utf8).str.slice(0, 10) >= lo)
        & (pl.col("_ds").cast(pl.Utf8).str.slice(0, 10) <= hi))
    print(f"窗口内封板样本 {p.height} 条 / {p['_ds'].n_unique()} 天")

    # 只保留合法标签。L_fix（T+1 收盘）在 T+1 交割制度下不可交易，
    # 用它做业绩对比会产生违规结论（见报告 §10 的错误更正）。
    has_lab = [c for c in ("L_fix2", "L_tradable") if c in p.columns]
    print(f"可用合法标签：{has_lab}")

    w = {d: C.DIM_WEIGHTS[d] for d in DIMS}
    w_eq = {d: 1.0 for d in DIMS}
    # D3 权重降 0（全样本证据见报告 §12）
    w_nod3 = {**w, "D3_sector": 0.0}
    w_eq_nod3 = {**w_eq, "D3_sector": 0.0}

    variants = [
        ("A 现行", {}, None),
        ("B 修日线方向", dict(DIR_FIX), None),
        ("C 修日线+翻D1", {**DIR_FIX, **D1_FLIP}, None),
        ("D 只翻D1", dict(D1_FLIP), None),
        ("E 修方向+D3降0", dict(DIR_FIX), "nod3"),
    ]

    rows = []
    for name, dirs, flag in variants:
        z = rebuild_dims(p, dirs) if dirs else p
        weights = [("先验权重", w), ("五维等权", w_eq)]
        if flag == "nod3":
            weights = [("先验-D3", w_nod3), ("等权-D3", w_eq_nod3)]
        for wname, ww in weights:
            s = score(z, ww)
            for lab in has_lab:
                for k in (3, 5, 10):
                    r = topk(s, k, lab, (C.GAP_Q_LOW, C.GAP_Q_HIGH))
                    rows.append({"方案": name, "权重": wname, "标签": lab,
                                 "K": k, **r})

    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(OUT)
    for r in t.iter_rows(named=True):
        print("  " + "  ".join(f"{k}={v}" for k, v in r.items() if v is not None))
    print(f"\n写入 {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
