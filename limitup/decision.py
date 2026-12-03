# -*- coding: utf-8 -*-
"""决策层：§7.1 Stage1 候选池 + §7.2 Stage2 入场 + §7.2.5 成交概率（R-57/R-58/R-61）。

入场顺序（§7.2.3，不得调换）：

  1 ``open_1`` 缺失                 → 放弃
  2 ``gap < 桶内20%分位``            → 放弃（过弱）
  3 ``gap > 桶内90%分位`` 或 ``>7%`` → 放弃（赔率不足）
  4 ``F30 < 3%``                    → 放弃（量能不足）
  5 ``eps < -3%`` 且 ``gap<=50%`` 且 ``F30>=5%`` → 买 1.5 倍仓
  6 ``eps < -1%`` 且 ``gap<=70%`` 且 ``F30>=3%`` → 买 标准仓
  7 ``eps > +2%``                   → 放弃（透支）
  8 其他                            → 放弃

成交判定（§7.2.5）在入场之后单独执行，把"买不进"从二值开关改成概率
（P-28）。**注意**：``p_fill < 0.2`` 才是放弃，不是"一字就放弃"。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import config as C


# ------------------------------------------------------------------ 候选池
def pick_topk(df: pl.DataFrame, score_col: str = "score",
              n_col: str | None = None) -> pl.DataFrame:
    """§7.1：``n_pool >= 25``，``K = clip(round(0.15*n), 5, 20)``，按 score 取 TopK。"""
    n = df.height if n_col is None else int(df[n_col].min())
    if n < C.POOL_MIN_N:
        return df.head(0)
    k = int(np.clip(round(C.K_FRAC * n), C.K_MIN, C.K_MAX))
    return df.sort(score_col, descending=True).head(k)


def pick_bottom_eps(df: pl.DataFrame, n_pool: int | None = None) -> pl.DataFrame:
    """§7.1 单阶段替代：``eps`` 最低的 K 只（G2 判「追强为负 alpha」时用）。

    与 ``pick_topk`` 的区别只在排序依据：不看因子强弱，只看竞价相对公允高开
    低开多少。K 仍按**整池**家数定（``n_pool``），候选范围由调用方先收窄到
    可交易的 ``gap`` 带内——否则「eps 最低」与「gap 不得过弱」两条规则会互斥，
    选出来的每一只都会被 §7.2.3 第 2 条否掉。
    """
    n = df.height if n_pool is None else int(n_pool)
    if n < C.POOL_MIN_N or not df.height:
        return df.head(0)
    k = int(np.clip(round(C.K_FRAC * n), C.K_MIN, C.K_MAX))
    return df.sort("eps", nulls_last=True).head(k)


# ------------------------------------------------------------------ 公允高开
def _cut_points(x: np.ndarray, n_bin: int) -> list[float]:
    """把参考集分成 ``n_bin`` 个等频箱的分位切点（升序，长度 ``n_bin-1``）。"""
    qs = np.linspace(0, 100, n_bin + 1)[1:-1]
    return [float(np.nanpercentile(x, q)) for q in qs]


def _assign_bin(col: str, cuts: list[float], n_bin: int) -> pl.Expr:
    """按参考集切点分箱，返回 ``0..n_bin-1``。

    必须用**参考集**的切点，不能对当期样本重新排名——当期只有一天的数据，
    重新排名会把整天的样本重铺到全部箱里（env 三分位更会退化成恒定值）。
    """
    e = pl.lit(0, dtype=pl.Int32)
    for c in cuts:
        e = e + (pl.col(col) > c).cast(pl.Int32)
    return e.clip(0, n_bin - 1).alias("_b" + col)


def gap_hat_buckets(df: pl.DataFrame, ref: pl.DataFrame | None = None,
                    n_q: int = 5, env_col: str | None = None,
                    min_bucket: int = 30) -> pl.DataFrame:
    """§7.2.1：``gap_hat = median(gap | raw 五分位, env 三分位, 近 250 日)``。

    参考集（``ref``）只用当日**之前**已产生 ``gap`` 的历史封板样本。当期样本的
    ``gap`` 要到 T+1 09:25 才有，用它自己的截面算 ``gap_hat`` 等于偷看答案。

    分箱边界取自参考集：五分位按参考集 ``score`` 分位切点，三分位按参考集
    ``env`` 分位切点，当期样本用同一组切点落箱。

    冷启动（§7.2.1）：桶内 ``< min_bucket`` → 一维五分位 → 全池中位数。
    """
    ref = ref if ref is not None else df
    ref = ref.drop_nulls(["gap", "score"])
    if not ref.height:
        return df.with_columns(pl.lit(None, dtype=pl.Float64).alias("gap_hat"))

    use_env = bool(env_col and env_col in ref.columns
                   and ref[env_col].is_not_null().any())
    ref = ref.with_columns(_assign_bin("score", _cut_points(ref["score"].to_numpy(), n_q), n_q))
    if use_env:
        env_ref = ref[env_col].drop_nulls().to_numpy()
        cuts_e = _cut_points(env_ref, 3)
        ref = ref.with_columns(_assign_bin(env_col, cuts_e, 3))
    else:
        ref = ref.with_columns(pl.lit(0, dtype=pl.Int32).alias("_b" + (env_col or "_env")))

    e_name = "_b" + (env_col or "_env")
    full = (ref.group_by(["_bscore", e_name]).agg(
        pl.col("gap").median().alias("gap_hat"), pl.len().alias("_n")))
    full = full.filter(pl.col("_n") >= min_bucket).select(["_bscore", e_name, "gap_hat"])
    one_d = (ref.group_by("_bscore").agg(
        pl.col("gap").median().alias("gap_hat1"), pl.len().alias("_n1")))
    one_d = one_d.filter(pl.col("_n1") >= min_bucket).select(["_bscore", "gap_hat1"])
    overall = float(ref["gap"].median())

    cuts_q = _cut_points(ref["score"].to_numpy(), n_q)
    cur = df.with_columns(_assign_bin("score", cuts_q, n_q))
    if use_env and env_col in cur.columns:
        cur = cur.with_columns(_assign_bin(env_col, cuts_e, 3))
    else:
        cur = cur.with_columns(pl.lit(0, dtype=pl.Int32).alias(e_name))

    cur = cur.join(full, on=["_bscore", e_name], how="left").join(one_d, on="_bscore", how="left")
    cur = cur.with_columns(
        pl.coalesce([pl.col("gap_hat"), pl.col("gap_hat1"), pl.lit(overall)])
        .alias("gap_hat"))
    return cur.drop(["_bscore", e_name, "gap_hat1", "_n", "_n1"], strict=False)


def calc_eps(df: pl.DataFrame) -> pl.DataFrame:
    """§7.2.2：``eps = gap_actual - gap_hat``。"""
    return df.with_columns((pl.col("gap") - pl.col("gap_hat")).alias("eps"))


# ------------------------------------------------------------------ 分位辅助
def add_gap_quantiles(df: pl.DataFrame) -> pl.DataFrame:
    """桶内 gap 分位（用于 §7.2.3 的 20%/50%/70%/90% 门槛）。"""
    if not df.height:
        for c in ("gap_q",):
            df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
        return df
    return df.with_columns(
        ((pl.col("gap").rank("average") - 0.5) / pl.len()).alias("gap_q"))


# ------------------------------------------------------------------ F30
def calc_f30(auction_amt_1: float, amount_1: float) -> float:
    """F30 竞价量能比 = ``auction_amt_1 / amount``（T 日成交额）。

    ``auction_amt_1`` 用首根分钟 bar 的成交额（含竞价，偏乐观）。
    """
    if amount_1 is None or amount_1 <= 0:
        return 0.0
    return auction_amt_1 / amount_1


# ------------------------------------------------------------------ 成交概率
def calc_p_fill(open_1: float | None, limit_px_1: float | None,
                auction_vol_1: float | None, order_vol: float,
                seal_vol_925: float | None = None,
                queue_discount: float = C.QUEUE_DISCOUNT,
                low_1: float | None = None) -> dict:
    """§7.2.5 成交概率（R-57）。

    返回 ``{p_fill, fill_mode, buy_px}``，``fill_mode``：

    * ``auction``     非一字，``p_fill = 1``，买入价 ``open_1``
    * ``open_board``  竞价一字但盘中开板（``low_1 < limit_px_1``），按开板价买入
    * ``none``        ``p_fill = 0``，买不到

    一字判据：``open_1 >= limit_px_1``。
    有 ``seal_vol_925`` → ``p = auction_vol_1/(order_vol+seal_vol_925)``；
    否则 → ``p = min(1, auction_vol_1/order_vol) * queue_discount``。
    """
    if open_1 is None or limit_px_1 is None or open_1 <= 0:
        return {"p_fill": 0.0, "fill_mode": "none", "buy_px": None}

    if open_1 < limit_px_1 - C.LIMIT_EPS:
        return {"p_fill": 1.0, "fill_mode": "auction", "buy_px": open_1}

    # 竞价一字：先看是否全天封死
    if low_1 is not None and low_1 < limit_px_1 - C.LIMIT_EPS:
        # B 类：盘中开板，能买到且价格更低 → 单列，不与竞价样本混合
        return {"p_fill": 1.0, "fill_mode": "open_board", "buy_px": limit_px_1}

    av = auction_vol_1 or 0.0
    if av <= 0 or order_vol <= 0:
        return {"p_fill": 0.0, "fill_mode": "none", "buy_px": None}
    if seal_vol_925 is not None and seal_vol_925 > 0:
        p = av / (order_vol + seal_vol_925)
    else:
        p = av / order_vol * queue_discount
    p = float(min(1.0, max(0.0, p)))
    mode = "auction"
    if p <= 0:
        return {"p_fill": 0.0, "fill_mode": "none", "buy_px": None}
    return {"p_fill": p, "fill_mode": mode, "buy_px": limit_px_1}


def sample_filled(p_fill: float, n_mc: int = C.MC_DRAWS,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """R-58 蒙特卡洛成交抽样，返回 ``(n_mc,)`` 的 0/1 数组。"""
    rng = rng or np.random.default_rng(0)
    return (rng.random(n_mc) < p_fill).astype(np.int8)


def fill_tiers(p_fill: float) -> dict:
    """R-58 三档成交假设的权重。

    * ``upper`` 上界：``p_fill = 1``（乐观，天花板参考）
    * ``expect`` 期望：按 ``p_fill`` 抽样（主结果）
    * ``lower`` 下界：一字的 ``p_fill`` 归零（悲观 = v6.5 口径）
    """
    lower = 0.0 if p_fill < 1.0 else 1.0
    return {"upper": 1.0, "expect": p_fill, "lower": lower}


# ------------------------------------------------------------------ 入场决策表
def entry_decision(row: dict, cfg: C = None) -> dict:
    """§7.2.3 入场决策表，返回 ``{action, size, reason}``。

    ``action``：``buy`` / ``skip``；``size``：仓位倍数（1.0 / 1.5）。
    """
    cfg = cfg or C.DEFAULT
    gap, eps, f30 = row.get("gap"), row.get("eps"), row.get("f30")
    gap_q = row.get("gap_q")

    if row.get("open_1") is None or (row.get("open_1") or 0) <= 0:
        return {"action": "skip", "size": 0.0, "reason": "无竞价成交"}
    if gap is None or gap_q is None:
        return {"action": "skip", "size": 0.0, "reason": "gap缺失"}
    if gap_q < C.GAP_Q_LOW:
        return {"action": "skip", "size": 0.0, "reason": "过弱-桶内20%"}
    if gap_q > C.GAP_Q_HIGH or gap > C.GAP_CAP:
        return {"action": "skip", "size": 0.0, "reason": "赔率不足-gap过高"}
    if f30 is None or f30 < C.F30_MIN:
        return {"action": "skip", "size": 0.0, "reason": "量能不足"}
    if eps is not None and eps > C.EPS_OVERDRAFT:
        return {"action": "skip", "size": 0.0, "reason": "透支-eps>+2%"}
    if (eps is not None and eps < C.EPS_DEEP and gap_q <= 0.50
            and f30 >= C.F30_STRONG):
        return {"action": "buy", "size": 1.5, "reason": "深度预期差"}
    if eps is not None and eps < C.EPS_STD and gap_q <= C.GAP_Q_MID70:
        return {"action": "buy", "size": 1.0, "reason": "标准预期差"}
    return {"action": "skip", "size": 0.0, "reason": "未触发放行条件"}
