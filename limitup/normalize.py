# -*- coding: utf-8 -*-
"""两级归一化（§6.1）与非单调因子通道（§6.2）。

    p_i = (rank(x_i, average, 方向) + 0.5) / (n_valid + 1)
    z_i = 2*p_i - 1

``rank`` 必须是 ``average`` 并列平均（G5）：``breaks`` 有大量并列 0，
默认 ``first`` 会给随机顺序，两次运行结果不一致。

缺失值口径（§6.1）：**只在完整样本集 M 上排名**，M = 所有 P0 因子非缺失。
禁止各因子独立排名后直接合成——那会让不同因子的样本集不一致，
维度 z 均值失去可比性。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import config as C
from .factors import FACTOR_DIR


def z_from_rank(x: np.ndarray, direction: int = +1) -> np.ndarray:
    """单因子截面 rank 归一化 → z ∈ (-1, 1)。

    ``direction``：``+1`` 越大越好、``-1`` 越小越好、``0`` 非单调（走
    :func:`u_shape_z`，此函数不处理）。
    """
    v = np.asarray(x, dtype=float)
    n_valid = np.isfinite(v).sum()
    z = np.full(v.shape, np.nan)
    if n_valid < 2:
        return z
    idx = np.isfinite(v)
    vals = v[idx]
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(len(vals), dtype=float)
    ranks[order] = np.arange(1, len(vals) + 1)
    # 并列平均：对相同值取平均秩（G5 要求）
    uniq, inv, cnt = np.unique(vals, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq))
    np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    if direction < 0:
        ranks = n_valid + 1 - ranks
    p = (ranks + 0.5) / (n_valid + 1)
    z[idx] = 2 * p - 1
    return z


def u_shape_z(x: np.ndarray, p_star: float = C.U_SHAPE_P) -> np.ndarray:
    """§6.2 方案 A（距最优）兜底：``z = -|p - p*|``，``p* = 0.5``。

    M3 定标前一律用它（强先验），M3 之后按 IC 形状在
    B 分桶 dummy / A 距最优 / C 样条之间选。
    """
    v = np.asarray(x, dtype=float)
    z = np.full(v.shape, np.nan)
    idx = np.isfinite(v)
    n = idx.sum()
    if n < 2:
        return z
    vals = v[idx]
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1)
    uniq, inv, cnt = np.unique(vals, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq))
    np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    p = (ranks + 0.5) / (n + 1)
    raw = -np.abs(p - p_star)
    z[idx] = 2 * (raw - raw.min()) / (raw.max() - raw.min() + 1e-12) - 1
    return z


def complete_subset(df: pl.DataFrame, factors: list[str],
                    min_frac: float = 0.7) -> tuple[pl.DataFrame, dict]:
    """§6.1 的完整样本集 M：所有 P0 因子非缺失。

    ``|M| < min_frac * n_pool`` 时不再强求完整，退回"逐因子可用样本"，
    并返回诊断（文档要求持续出现该情况应改中位数填充 + missing_dummy，
    这里只做披露）。
    """
    if not factors:
        return df, {"n_pool": df.height, "n_complete": 0, "strict": False}
    m = df.drop_nulls(subset=factors)
    frac = m.height / df.height if df.height else 0.0
    strict = frac >= min_frac
    return (m if strict else df), {
        "n_pool": df.height,
        "n_complete": m.height,
        "complete_frac": frac,
        "strict": strict,
    }


def zscore_frame(df: pl.DataFrame, factors: list[str],
                 by: str = "_ds") -> pl.DataFrame:
    """逐日截面归一化，返回附加 ``z_<factor>`` 列的面板。

    非单调因子（``FACTOR_DIR == 0``）走 :func:`u_shape_z`。
    """
    if not factors:
        return df
    out_frames = []
    for d, g in df.partition_by(by, as_dict=True).items():
        cols = {}
        for f in factors:
            if f not in g.columns:
                continue
            arr = g[f].cast(pl.Float64).to_numpy()
            direction = FACTOR_DIR.get(f, +1)
            cols[f"z_{f}"] = (u_shape_z(arr) if direction == 0
                              else z_from_rank(arr, direction))
        if not cols:
            out_frames.append(g)
            continue
        # NaN（样本不足/缺失）统一转 null，否则 mean_horizontal 会被 NaN 污染
        zdf = pl.DataFrame(cols).with_columns(pl.all().fill_nan(None))
        out_frames.append(pl.concat([g, zdf], how="horizontal"))
    return pl.concat(out_frames, how="diagonal_relaxed")


def dimension_scores(df: pl.DataFrame) -> pl.DataFrame:
    """§6.3 维度合成：维度内 z 均值（D3/D5 按先验权重加权）。"""
    from .factors import DIM_FACTORS

    exprs = []
    for dim, fs in DIM_FACTORS.items():
        zc = [f"z_{f}" for f in fs if f"z_{f}" in df.columns]
        if not zc:
            continue
        inner = C.DIM_INNER.get(dim.rsplit("_", 1)[-1].upper()) or \
            C.DIM_INNER.get(dim.split("_")[0])
        if inner:
            num, den = None, None
            for f in fs:
                z = f"z_{f}"
                if z not in df.columns:
                    continue
                w = inner.get(f, 0.0)
                term = pl.col(z) * w
                num = term if num is None else num + term
                den = (pl.col(z).is_not_null().cast(pl.Float64) * w
                       if den is None
                       else den + pl.col(z).is_not_null().cast(pl.Float64) * w)
            if num is not None:
                exprs.append((num / den).alias(dim))
            continue
        exprs.append(pl.mean_horizontal(zc).alias(dim))
    return df.with_columns(exprs) if exprs else df
