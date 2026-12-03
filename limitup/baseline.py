# -*- coding: utf-8 -*-
"""基准对照（§9.9 "beat the pool"）。

策略的 ``net`` 必须与同一池子的基准比，而不是与 0 比。若"随机选 K 只"
就接近策略收益，说明分数没有增量，模型只是把池子的 β 拿了一遍。

基准清单（同一池、同一入场、**同一退出规则**，R-48）：

* ``全池等权``      池内每只都买（超过份额时按日期等分，这里取全池均值，不设份额）
* ``随机K只``       随机抽 K 只，重复 ``n_draw`` 次给分布
* ``gap最低K``      只用 gap（不评分），验证"分数是否有超额"
* ``分数最低K``     反序，检验方向
* ``首板K``         只用 consecutive_limit_ups==1 过滤（最朴素的规则）
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from . import config as C
from . import decision as dc
from . import holding as hd
from . import labels as lb
from .config import Cfg


def _pool_returns(pool: pl.DataFrame, daily: pl.DataFrame,
                  minutes: dict[str, pl.DataFrame], cfg: Cfg,
                  mode: str = "E0") -> pl.DataFrame:
    """给定候选子集，算它们的净收益（不做份额约束、不抽样成交）。

    保留 ``gap / score / eps / consecutive_limit_ups`` 等分列，
    以便后续在**已算好的收益表**上做重抽样（避免反复跑状态机）。
    """
    rows = []
    carry = [c for c in ("gap", "score", "eps", "consecutive_limit_ups",
                         "p_fill", "fill_mode") if c in pool.columns]
    for r in pool.iter_rows(named=True):
        bd, op = r.get("date_1") or r.get("date_next"), r.get("open_1")
        if bd is None or op is None:
            continue
        bd_date = bd if isinstance(bd, dt.date) else dt.date.fromisoformat(str(bd)[:10])
        sd = daily.filter(pl.col("symbol") == r["symbol"])
        buy = sd.filter(pl.col("date") == bd_date)
        if not buy.height:
            continue
        buy_f = float(buy["f"][0])
        res = hd.run_holding({"symbol": r["symbol"], "buy_date": bd_date,
                              "buy_px": float(op), "buy_f": buy_f},
                             sd, minutes, cfg, mode)
        gross = lb.calc_trade_return(float(op) * (1 + cfg.buy_slip), buy_f,
                                     float(res["sell_px"]) * (1 - cfg.sell_slip),
                                     float(res["sell_f"]))
        rows.append({"symbol": r["symbol"], "signal_date": r.get("_signal_date"),
                     "ret_net": gross - (2 * cfg.commission + cfg.stamp),
                     "hold_days": res["hold_days"],
                     **{c: r.get(c) for c in carry}})
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def _score(pool: pl.DataFrame, col: str = "ret_net") -> dict | None:
    if pool is None or not pool.height:
        return None
    r = pool.filter(pl.col(col).is_not_null())[col].to_numpy()
    if not r.size:
        return None
    return {"笔数": int(r.size), "net均值%": float(r.mean() * 100),
            "胜率%": float((r > 0).mean() * 100),
            "平均持有天数": float(pool.filter(pl.col(col).is_not_null())
                             ["hold_days"].mean())}


def run_baselines(signals_pool: pl.DataFrame, daily: pl.DataFrame,
                  minutes: dict[str, pl.DataFrame], cfg: C.Cfg = None,
                  mode: str = "E0", n_draw: int = 200,
                  seed: int = 0, k: int | None = None) -> pl.DataFrame:
    """生成基准对照表。``signals_pool`` 是**池级**面板（不是 TopK）。

    若只有 TopK 信号表，请先调用 :func:`expand_pool` 得到池级面板，
    否则"全池等权""随机K只"都无法算。

    实现上先对**全池跑一次**状态机（``allp``），后续所有基准都在
    这张已算好的收益表上做筛选/重抽样——原实现对 200 次抽样各跑一遍
    状态机，12 天池子要几分钟。
    """
    cfg = cfg or C.DEFAULT
    if signals_pool is None or not signals_pool.height:
        return pl.DataFrame()
    k = k or C.K_MIN
    rows = []
    rng = np.random.default_rng(seed)

    allp = _pool_returns(signals_pool, daily, minutes, cfg, mode)
    rows.append({"基准": "全池等权（所有封板股）", **(_score(allp) or {})})

    dates = (allp["signal_date"].unique().to_list()
             if "signal_date" in allp.columns else [])

    # 2) 随机 K 只（按日分组抽样；在全池收益表上重抽，不重跑状态机）
    if dates:
        draws = []
        for _ in range(n_draw):
            parts = []
            for d in dates:
                g = allp.filter(pl.col("signal_date") == d)
                if not g.height:
                    continue
                n = min(k, g.height)
                idx = np.sort(rng.choice(g.height, n, replace=False))
                parts.append(g[idx])
            if not parts:
                continue
            v = _score(pl.concat(parts))
            if v:
                draws.append(v["net均值%"])
        if draws:
            rows.append({"基准": f"随机K只（K={k}，{n_draw}次）",
                         "笔数": None,
                         "net均值%": float(np.mean(draws)),
                         "胜率%": None,
                         "平均持有天数": None,
                         "5%分位%": float(np.percentile(draws, 5)),
                         "95%分位%": float(np.percentile(draws, 95))})

    # 3) 只用 gap（每日最低 K 只）
    if "gap" in allp.columns:
        parts = [allp.filter(pl.col("signal_date") == d).sort("gap").head(k)
                 for d in dates]
        parts = [p for p in parts if p.height]
        if parts:
            rows.append({"基准": f"仅gap最低（K={k}）",
                         **(_score(pl.concat(parts)) or {})})

    # 4) 分数最低 K（反向检验）
    if "score" in allp.columns:
        parts = [allp.filter(pl.col("signal_date") == d).sort("score").head(k)
                 for d in dates]
        parts = [p for p in parts if p.height]
        if parts:
            rows.append({"基准": f"分数最低（K={k}，反向检验）",
                         **(_score(pl.concat(parts)) or {})})

    # 5) 分数最高 K（策略本体，仅作对照行：不含 gap/eps 过滤）
    if "score" in allp.columns:
        parts = [allp.filter(pl.col("signal_date") == d)
                 .sort("score", descending=True).head(k) for d in dates]
        parts = [p for p in parts if p.height]
        if parts:
            rows.append({"基准": f"分数最高（K={k}，策略本体）",
                         **(_score(pl.concat(parts)) or {})})

    # 6) 首板 only
    if "consecutive_limit_ups" in allp.columns:
        sub = allp.filter(pl.col("consecutive_limit_ups") == 1)
        if sub.height:
            rows.append({"基准": "仅首板（全买）", **(_score(sub) or {})})

    return pl.DataFrame(rows, infer_schema_length=None)


def expand_pool(days: list[str], scored: pl.DataFrame,
                use_env_gate: bool = False) -> pl.DataFrame:
    """把评分面板扩成"池级候选"（用于基准），不做 TopK、不做 gap 过滤。"""
    from . import scoring as sc
    env = {}
    if use_env_gate:
        e = sc.build_env_score(scored)
        env = {str(r["date"]): r["env_score_prev"] for r in e.iter_rows(named=True)}
    out = []
    for d in days:
        day = scored.filter(pl.col("date") == pl.lit(d).str.to_date())
        pool = day.filter(pl.col("is_sealed"))
        if pool.height < C.POOL_MIN_N:
            continue
        if use_env_gate and not sc.env_gate(env.get(d)):
            continue
        out.append(pool.with_columns(pl.lit(d).alias("_signal_date")))
    if not out:
        return pl.DataFrame()
    return pl.concat(out, how="diagonal_relaxed")


def strategy_vs_baseline(strategy_net: float | None,
                         baseline: pl.DataFrame) -> pl.DataFrame:
    """策略 vs 基准的增量（§9.9 "beat the pool"）。"""
    if baseline is None or not baseline.height or strategy_net is None:
        return pl.DataFrame()
    return baseline.with_columns(
        pl.lit(strategy_net).alias("策略net%"),
        (pl.lit(strategy_net) - pl.col("net均值%")).alias("相对基准增量%"))
