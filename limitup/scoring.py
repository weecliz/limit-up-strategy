# -*- coding: utf-8 -*-
"""打分层（§6.3/§6.4）与情绪分（§6.5）。

``score`` = Σ_d w_d · D_d，用先验权重（§6.4）。权重定标属 M3（G7），
当前一律按先验，落盘时标注状态。

``env_score``（§6.5）：昨日涨停今日均 ``L_fix`` 0.35 / 连板晋级率 0.25 /
炸板率 0.20 / 封板家数分位 0.10 / 跌停家数分位 0.10，输出 0–100 分。
**用途**：入场门槛（``< 30`` 不交易）、分层、``gap_hat`` 分桶维度。
预警（§6.5）：最大权重项与当日 ``L_fix`` 自相关，须做归因，别把择时当选股。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import config as C


def compose_score(df: pl.DataFrame, weights: dict[str, float] | None = None
                  ) -> pl.DataFrame:
    """维度加权合成 ``score``；缺失维度的权重自动重分配。"""
    w = weights or C.DIM_WEIGHTS
    num, den = None, None
    for dim, wd in w.items():
        if dim not in df.columns:
            continue
        term = pl.col(dim).fill_null(0.0) * wd
        mask = pl.col(dim).is_not_null().cast(pl.Float64) * wd
        num = term if num is None else num + term
        den = mask if den is None else den + mask
    if num is None:
        return df.with_columns(pl.lit(None, dtype=pl.Float64).alias("score"))
    return df.with_columns((num / den).alias("score"))


def score_within_pool(df: pl.DataFrame, weights: dict[str, float] | None = None,
                      pool_filter: bool = True) -> pl.DataFrame:
    """算 ``score``；池内分位单独存为 ``score_pct``（P-1：池内排名跨日
    不可比，只作展示）。

    **返回值保留全量面板**：状态机需要逐日推进非涨停日，裁掉会破坏
    ``run_holding`` 的日序列。``pool_filter=True`` 时非池内行 ``score`` 为空。
    """
    w = weights or C.DIM_WEIGHTS
    if not pool_filter:
        return compose_score(df, w)
    scored = compose_score(df.filter(pl.col("is_sealed")), w)
    keep = [c for c in ("symbol", "date", "score") if c in scored.columns]
    out = df.join(scored.select(keep), on=["symbol", "date"], how="left",
                  coalesce=True)
    return out.with_columns(
        ((pl.col("score").rank("average") - 0.5)
         / pl.col("score").count().over("date") * 100).alias("score_pct"))


# ------------------------------------------------------------------ env_score
def _pct_rank(s: pl.Expr) -> pl.Expr:
    """历史分位（0–100）。"""
    return (s.rank("average") - 0.5) / pl.len() * 100


def build_env_score(daily: pl.DataFrame) -> pl.DataFrame:
    """逐日市场情绪分（§6.5）。

    输入：``daily`` 需含 ``date, is_sealed, is_touched, limit_down_px,
    raw_close, L_fix, consecutive_limit_ups``。

    返回 ``date, env_score, 昨日涨停今日均ret, 连板晋级率, 炸板率,
    封板家数分位, 跌停家数分位``。
    """
    d = daily.sort(["symbol", "date"])
    # 昨日涨停 → 今日 L_fix（今日已可观测，T 日盘后算次日用）
    d = d.with_columns([
        pl.col("is_sealed").shift(1).over("symbol").alias("_lu_pre"),
        pl.col("is_touched").shift(1).over("symbol").alias("_touch_pre"),
    ])
    d = d.with_columns([
        (pl.col("is_sealed") & pl.col("_lu_pre").fill_null(False))
        .cast(pl.Int8).alias("_promo"),        # 连板晋级（昨日封、今日封）
        ((~pl.col("is_sealed")) & pl.col("is_touched")).alias("_broke"),
    ])
    g = d.group_by("date").agg([
        pl.col("consecutive_limit_ups").len().alias("n_all"),
        pl.col("is_sealed").sum().alias("lu_n"),
        pl.col("is_touched").sum().alias("touch_n"),
        pl.col("_broke").sum().alias("broke_n"),
        (pl.col("raw_close") <= pl.col("limit_down_px") + C.PRICE_EPS)
        .sum().alias("ld_n"),
        pl.col("L_fix").filter(pl.col("_lu_pre").fill_null(False)).mean()
        .alias("lu_ret"),
        pl.col("_promo").sum().alias("promo_n"),
        pl.col("_lu_pre").fill_null(False).sum().alias("lu_pre_n"),
    ]).sort("date")
    g = g.with_columns([
        (pl.col("promo_n") / pl.col("lu_pre_n").clip(1)).alias("连板晋级率"),
        (pl.col("broke_n") / pl.col("touch_n").clip(1)).alias("炸板率"),
        _pct_rank(pl.col("lu_n")).alias("封板家数分位"),
        _pct_rank(pl.col("ld_n")).alias("跌停家数分位"),
        pl.col("lu_ret").fill_null(0.0).alias("昨日涨停今日均ret"),
    ])
    g = g.with_columns([
        (_pct_rank(pl.col("昨日涨停今日均ret")) * 0.35
         + pl.col("连板晋级率") * 100 * 0.25
         + (100 - pl.col("炸板率") * 100) * 0.20
         + pl.col("封板家数分位") * 0.10
         + (100 - pl.col("跌停家数分位")) * 0.10).alias("env_score")
    ])
    # env_score 用 T 日信息 → T+1 才可用，故 shift(1) 供次日入场使用
    g = g.with_columns(pl.col("env_score").shift(1).alias("env_score_prev"))
    return g


def env_gate(env_prev: float | None) -> bool:
    """§7.2 第 2 条：``env_score < 30`` → 次日不交易（门槛未定）。"""
    if env_prev is None:
        return True
    return env_prev >= C.ENV_THRESHOLD
