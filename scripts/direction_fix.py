"""方向修复实验：把逐因子方向/形状换成全样本实测结论，看组合收益能否转正。

要修的两类问题
--------------
1. ``normalize.u_shape_z`` 把 ``p*=0.5`` 当最优点，即**中间分位得分最高**。
   但 §5.1 标的 U 形是「两端好、中间差」。以 F10 为例，实测十分位
   ``+0.06 -0.32 -0.23 -0.03 -0.11 -0.16 +0.06 +0.19 +0.27 +0.25``
   两端为正、中间为负，现实现恰好把两端打成最低分。
2. ``FACTOR_DIR`` 里若干方向与实测相反（F20 现为 -1、实测 +0.042；
   F18a 现为 +1、实测 -0.016）。

实验设计
--------
对照组全部用**同一个面板、同一套 gap 带、同一个 E0 出场、同一个成本**，
只改「因子 → z」这一步，因此差值可归因于方向修正本身。

版本
----
``V0 现状``       FACTOR_DIR 原值 + u_shape(p*=0.5)
``V1 修 U 形``     u_shape 改为「两端都好」``z = max(p, 1-p)``
``V2 修方向``     在 V1 基础上，按实测把 F20/F18a/F09/F11 的 dir 改掉
``V3 去死因子``   在 V2 基础上，剔除 IC 绝对值 < 0.01 的因子（噪声清零）
``V4 重定权``     在 V3 基础上，维度权重改按实测 IC 的正负与大小

**注意**：这些都是**样本内**结论。V4 的权重尤其容易过拟合，故额外给
「2020–2024 定参 / 2025–2026 检验」的样本外对照。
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
OUT = f"{C.REPORTS}/direction_fix.csv"

DIMS = ["D2_turn", "D3_sector", "D4_position", "D5_character"]
DIM_OF = {**{f: d for d, fs in fx.DIM_FACTORS.items() for f in fs}}

# 实测方向（来自 scripts/factor_direction.py 的全样本输出）
# F09/F10/F11 实测均为**单调递增**：``scripts/dim_inner.py`` 的通道对比显示
# F09 单调 +0.0225 vs U 形 −0.0168、F10 +0.0389 vs +0.0178、F11 +0.0107 vs
# +0.0078 —— U 形先验对这三个因子整体不成立，故一律走单调。
DIR_FIX = {"F09": +1, "F10": +1, "F11": +1, "F13": -1, "F15": -1, "F16": +1,
           "F17": -1, "F18a": -1, "F18b": +1, "F19": +1, "F20": +1,
           "F21": +1, "F22": +1, "F23": -1}


def load() -> pl.DataFrame:
    p = pl.read_parquet(PANEL)
    eps = C.PRICE_EPS
    p = p.with_columns(
        ~((pl.col("open_1") >= pl.col("limit_px_1") - eps)
          & (pl.col("low_1") >= pl.col("limit_px_1") - eps)).alias("_buy"))
    return p.filter(pl.col("_buy") & pl.col(LABEL).is_not_null())


def z_both_ends(x: np.ndarray) -> np.ndarray:
    """U 形正确实现：两端都好，中间最差。``z = 2*max(p,1-p) - 1``。"""
    v = np.asarray(x, dtype=float)
    z = np.full(v.shape, np.nan)
    idx = np.isfinite(v)
    n = int(idx.sum())
    if n < 2:
        return z
    vals = v[idx]
    order = np.argsort(vals, kind="mergesort")
    r = np.empty(n, dtype=float)
    r[order] = np.arange(1, n + 1)
    uniq, inv, cnt = np.unique(vals, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq))
    np.add.at(sums, inv, r)
    r = (sums / cnt)[inv]
    pp = (r + 0.5) / (n + 1)
    z[idx] = 2 * np.maximum(pp, 1 - pp) - 1
    return z


def z_for(df: pl.DataFrame, factors: list[str], dirs: dict[str, int],
          fix_u: bool, drop: set[str]) -> pl.DataFrame:
    """逐日截面归一化 → 维度合成。``fix_u`` 决定 U 形通道走哪种实现。"""
    out = []
    for g in df.partition_by("_ds", as_dict=True).values():
        cols = {}
        for f in factors:
            if f not in g.columns or f in drop:
                continue
            arr = g[f].cast(pl.Float64).to_numpy()
            d = dirs.get(f, +1)
            if d == 0:
                cols[f"z_{f}"] = z_both_ends(arr) if fix_u else nz.u_shape_z(arr)
            else:
                cols[f"z_{f}"] = nz.z_from_rank(arr, d)
        if not cols:
            out.append(g)
            continue
        zdf = pl.DataFrame(cols).with_columns(pl.all().fill_nan(None))
        out.append(pl.concat([g, zdf], how="horizontal"))
    z = pl.concat(out, how="diagonal_relaxed")
    return nz.dimension_scores(z)


def compose(df: pl.DataFrame, w: dict[str, float]) -> pl.Series:
    ww = {d: v for d, v in w.items() if d in df.columns and v > 0}
    num = den = None
    for d, wd in ww.items():
        t = pl.col(d).fill_null(0.0) * wd
        m = pl.col(d).is_not_null().cast(pl.Float64) * wd
        num = t if num is None else num + t
        den = m if den is None else den + m
    if num is None:
        return pl.Series("score", [None] * df.height, dtype=pl.Float64)
    return df.select((num / den).alias("score"))["score"]


def run(df: pl.DataFrame, w: dict[str, float], k: int = 5) -> dict:
    """E0 + 成本，TopK by score。"""
    q = df.with_columns(score=compose(df, w))
    q = q.filter(
        (pl.col("gap").abs() <= C.GAP_CAP)
        & (pl.col("gap").rank("average").over("_ds")
           / pl.len().over("_ds") >= C.GAP_Q_LOW)
        & (pl.col("gap").rank("average").over("_ds")
           / pl.len().over("_ds") <= C.GAP_Q_HIGH)
        & pl.col("score").is_not_null())
    if not q.height:
        return {"笔数": 0}
    top = (q.sort("score", descending=True, nulls_last=True)
           .group_by("_ds", maintain_order=True).head(k))
    r = top[LABEL].to_numpy().astype(float) - C.COST_ROUND_TRIP
    day = (top.group_by("_ds").agg(pl.col(LABEL).mean().alias("d"))["d"]
           .to_numpy().astype(float) - C.COST_ROUND_TRIP)
    return {
        "笔数": int(r.size),
        "net均值%": round(float(r.mean() * 100), 3),
        "胜率%": round(float((r > 0).mean() * 100), 1),
        "逐日均值%": round(float(day.mean() * 100), 3),
        "逐日胜率%": round(float((day > 0).mean() * 100), 1),
        "5%分位%": round(float(np.percentile(r, 5) * 100), 2),
    }


def ic_of(df: pl.DataFrame, col: str, label: str) -> tuple[float, int]:
    ics = []
    for g in df.filter(pl.col(col).is_not_null()).partition_by("_ds",
                                                              as_dict=True).values():
        if g.height < 10:
            continue
        v = ev.spearman(g[col].cast(pl.Float64).to_numpy(),
                        g[label].cast(pl.Float64).to_numpy())
        if np.isfinite(v):
            ics.append(v)
    return (float(np.mean(ics)) if ics else 0.0), len(ics)


def main() -> None:
    p = load()
    factors = [f for f in fx.FACTOR_DESC if f in p.columns]
    print(f"样本 {p.height} 条 / {p['_ds'].n_unique()} 天 / 因子 {len(factors)} 个")

    # 参数在 2020–2024 定，2025–2026 检验
    tr = p.filter(pl.col("_ds") < "2025-01-01")
    te = p.filter(pl.col("_ds") >= "2025-01-01")
    print(f"训练段 {tr.height} 条 / 检验段 {te.height} 条\n")

    prior = {d: C.DIM_WEIGHTS[d] for d in DIMS}
    versions = [
        ("V0 现状", fx.FACTOR_DIR, False, prior),
        ("V1 修U形", fx.FACTOR_DIR, True, prior),
        ("V2 修方向", DIR_FIX, True, prior),
        ("V3 去死因子", DIR_FIX, True, prior),
        ("V4 重定权", DIR_FIX, True, None),   # 权重下面单独算
    ]

    # V3 的剔除集：训练段 IC 绝对值 < 0.01
    dead = set()
    for f in factors:
        ic, n = ic_of(tr, f, LABEL)
        if abs(ic) < 0.01:
            dead.add(f)
    print(f"V3 剔除的噪声因子（训练段 |IC|<0.01）：{sorted(dead)}\n")

    # V4 权重：维度 IC（训练段）正部的归一
    rows = []
    for name, dirs, fix_u, w in versions:
        drop = dead if name.startswith("V3") or name.startswith("V4") else set()
        z = z_for(p, factors, dirs, fix_u, drop)
        # 注意：**不要**人工翻转 D2/D3。之前的版本翻了，那是把方向 bug 的
        # 后果重复计算了一遍。修好成分方向后四个维度 IC 全为正：
        # D2 +0.0380 / D3 +0.0144 / D4 +0.0514 / D5 +0.0231。
        # 训练/检验段必须从**新算的 z** 切，不能用原始面板（那些维度列是旧口径）
        zt = z.filter(pl.col("_ds") < "2025-01-01")
        zv = z.filter(pl.col("_ds") >= "2025-01-01")
        if w is None:
            ic_tr = {}
            for d in DIMS:
                if d in zt.columns:
                    v, _ = ic_of(zt, d, LABEL)
                    ic_tr[d] = max(v, 0.0)
            s = sum(ic_tr.values())
            w = {d: v / s for d, v in ic_tr.items()} if s > 0 else {d: 0.25 for d in DIMS}
            print(f"{name} 权重：" + "  ".join(f"{d}={v:.3f}" for d, v in w.items()))
        for seg, sub in (("全样本", z), ("训练段", zt), ("检验段", zv)):
            r = run(sub, w, k=5)
            rows.append({"版本": name, "区间": seg, **r})

    t = pl.DataFrame(rows)
    t.write_csv(OUT)
    print()
    for r in t.iter_rows(named=True):
        print("  " + "  ".join(f"{k}={v}" for k, v in r.items()))
    print(f"\n写入 {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
