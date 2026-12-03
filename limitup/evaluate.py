# -*- coding: utf-8 -*-
"""评估层（§9.4 指标矩阵 / §9.6 gap 剥离 / §9.8 偏差披露 / §9.9 天花板）。

关键约束：
  * 因子检验只用 ``L_fix``（不可交易，但衡量预测力足够），
    业绩陈述只用 ``L_real`` / ``L_tradable``（R-47）。
  * ``excess`` 的基准与 TopK 必须用**同一套退出规则**（R-48），
    否则差值混入退出规则贡献。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import config as C


# ------------------------------------------------------------------ IC
def _rank(a: np.ndarray) -> np.ndarray:
    """并列平均秩（G5 要求 average）。"""
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(1, len(a) + 1)
    uniq, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq))
    np.add.at(sums, inv, ranks)
    return (sums / cnt)[inv]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman 秩相关（无 scipy 依赖）。"""
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    return float(np.corrcoef(_rank(x[m]), _rank(y[m]))[0, 1])


def ic_series(df: pl.DataFrame, factor: str, label: str = "L_fix",
              by: str = "_ds") -> pl.DataFrame:
    """逐日截面 IC（已剔除 NaN：全并列截面 spearman 无定义）。"""
    rows = []
    for d, g in df.partition_by(by, as_dict=True).items():
        if factor not in g.columns or label not in g.columns:
            continue
        ic = spearman(g[factor].cast(pl.Float64).to_numpy(),
                      g[label].cast(pl.Float64).to_numpy())
        if ic is None or not np.isfinite(ic):
            continue
        rows.append({"date": d if isinstance(d, str) else str(d),
                     "IC": ic, "n": g.height})
    return pl.DataFrame(rows, infer_schema_length=None)


def newey_west_t(x: np.ndarray, lag: int = C.NW_LAG) -> float:
    """NW t 值（对均值）。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 3:
        return float("nan")
    mu = x.mean()
    e = x - mu
    var = float((e ** 2).sum() / n)
    for l in range(1, min(lag, n - 1) + 1):
        w = 1 - l / (lag + 1)
        var += 2 * w * float((e[l:] * e[:-l]).sum() / n)
    if var <= 0:
        return float("nan")
    return mu / np.sqrt(var / n)


def factor_report(df: pl.DataFrame, factors: list[str],
                  label: str = "L_fix", gap_col: str = "gap") -> pl.DataFrame:
    """§9.6 gap 剥离检验表：``IC_gap`` / ``IC_resid`` / 形状 / 判定。"""
    rows = []
    for f in factors:
        if f not in df.columns:
            continue
        ic_g = ic_series(df, f, gap_col)
        ic_r = ic_series(df, f, label)
        mg = ic_g["IC"].mean() if ic_g.height else None
        mr = ic_r["IC"].mean() if ic_r.height else None
        tg = newey_west_t(ic_g["IC"].to_numpy()) if ic_g.height else None
        tr = newey_west_t(ic_r["IC"].to_numpy()) if ic_r.height else None
        shape = _shape(df, f, label)
        rows.append({
            "因子": f, "IC_gap": mg, "IC_gap_t": tg,
            "IC_resid": mr, "IC_resid_t": tr,
            "IC胜率": float((ic_r["IC"] > 0).mean()) if ic_r.height else None,
            "IR": (mr / ic_r["IC"].std()) if (ic_r.height > 1
                                              and ic_r["IC"].std())  else None,
            "形状": shape, "判定": _verdict(mg, tg, mr, tr, shape),
            "有效天数": ic_r.height,
        })
    return pl.DataFrame(rows, infer_schema_length=None)


def _shape(df: pl.DataFrame, factor: str, label: str, n_q: int = 5) -> str:
    """五分位单调性 + U 形判定（§6.2 形状列）。"""
    sub = df.filter(pl.col(factor).is_not_null() & pl.col(label).is_not_null())
    if sub.height < 50:
        return "样本不足"
    q = sub.with_columns(
        ((pl.col(factor).rank("average") / pl.len() * n_q).ceil()
         .clip(1, n_q).cast(pl.Int32)).alias("_q"))
    m = q.group_by("_q").agg(pl.col(label).mean().alias("_m")).sort("_q")["_m"].to_numpy()
    if len(m) < n_q:
        return "样本不足"
    diffs = np.diff(m)
    if (diffs >= 0).all():
        return "单调递增"
    if (diffs <= 0).all():
        return "单调递减"
    if m[0] > m[n_q // 2] and m[-1] > m[n_q // 2]:
        return "U形"
    if m[0] < m[n_q // 2] and m[-1] < m[n_q // 2]:
        return "倒U形"
    return "无序"


def _verdict(ic_gap, t_gap, ic_resid, t_resid, shape: str) -> str:
    """§9.6 规则：``IC_gap`` 显著 + ``IC_resid`` 不显著 → 清零；
    同号显著 → 保留；异号 → 反向或剔除；U 形且 ``IC_resid≈0`` → 不得清零。"""
    if ic_resid is None or ic_gap is None:
        return "样本不足"
    sig_r = t_resid is not None and np.isfinite(t_resid) and abs(t_resid) >= C.IC_T_MIN
    sig_g = t_gap is not None and np.isfinite(t_gap) and abs(t_gap) >= C.IC_T_MIN
    if shape in ("U形", "倒U形"):
        return "保留（走非单调通道）"
    if sig_g and not sig_r:
        return "清零（只解释 gap）"
    if sig_r and np.sign(ic_resid) == np.sign(ic_gap):
        return "保留"
    if sig_r and np.sign(ic_resid) != np.sign(ic_gap):
        return "反向或剔除"
    return "证据不足"


def layered_ic(df: pl.DataFrame, factor: str, label: str = "L_fix") -> pl.DataFrame:
    """G6：首板/2板/3板+ × 低位/高位 四组 IC 同号。"""
    sub = df.filter(pl.col("consecutive_limit_ups").is_not_null()
                    & pl.col(factor).is_not_null()
                    & pl.col(label).is_not_null())
    if not sub.height:
        return pl.DataFrame()
    sub = sub.with_columns([
        pl.when(pl.col("consecutive_limit_ups") <= 1).then(pl.lit("首板"))
        .when(pl.col("consecutive_limit_ups") == 2).then(pl.lit("2板"))
        .otherwise(pl.lit("3板+")).alias("板位"),
    ])
    med = sub.select(pl.col(factor).median()).item()
    sub = sub.with_columns(
        pl.when(pl.col(factor) >= med).then(pl.lit("高位"))
        .otherwise(pl.lit("低位")).alias("位置"))
    rows = []
    for (bd, pos), g in sub.group_by(["板位", "位置"], maintain_order=True):
        ic = spearman(g[factor].cast(pl.Float64).to_numpy(),
                      g[label].cast(pl.Float64).to_numpy())
        rows.append({"板位": bd, "位置": pos, "IC": ic, "n": g.height})
    return pl.DataFrame(rows, infer_schema_length=None)


def quintile_returns(df: pl.DataFrame, factor: str,
                     label: str = "L_fix") -> pl.DataFrame:
    """Q1–Q5 分层收益（单调性检验）。"""
    sub = df.filter(pl.col(factor).is_not_null() & pl.col(label).is_not_null())
    if sub.height < 25:
        return pl.DataFrame()
    sub = sub.with_columns(
        ((pl.col(factor).rank("average") / pl.len() * 5).ceil().clip(1, 5)
         .cast(pl.Int32)).alias("_q"))
    return (sub.group_by("_q").agg([
        pl.col(label).mean().alias("平均收益%"),
        pl.len().alias("n")]).sort("_q")
        .with_columns((pl.col("平均收益%") * 100).alias("平均收益%")))


def ic_decay(df: pl.DataFrame, factors: list[str],
             lags=(1, 2, 3, 5, 10)) -> pl.DataFrame:
    """§9.7 IC 衰减（半衰期 < 3 日 → 不可交易）。"""
    rows = []
    for f in factors:
        if f not in df.columns:
            continue
        base = ic_series(df, f, "L_fix")
        r = {"因子": f, "IC(0)": base["IC"].mean() if base.height else None}
        for lag in lags:
            lab = f"_L_fix_lag{lag}"
            if lab not in df.columns:
                continue
            ic = ic_series(df, f, lab)
            r[f"IC({lag})"] = ic["IC"].mean() if ic.height else None
        rows.append(r)
    return pl.DataFrame(rows, infer_schema_length=None)


def corr_matrix(df: pl.DataFrame, factors: list[str],
                by: str = "_ds") -> pl.DataFrame:
    """§9.7 共线：维度内 |ρ|>0.6 合并（这里给因子级相关矩阵）。"""
    fs = [f for f in factors if f in df.columns]
    if not fs:
        return pl.DataFrame()
    arrs = [df[f].cast(pl.Float64).to_numpy() for f in fs]
    n = len(fs)
    m = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            m[i, j] = spearman(arrs[i], arrs[j])
    out = {fs[j]: pl.Series(fs[j], m[:, j]) for j in range(n)}
    return pl.DataFrame({"因子": fs, **out})


# ------------------------------------------------------------------ 披露
def drop_top_pct_net(trades: pl.DataFrame, pct: float = C.TOP_KILL_PCT,
                     col: str = "ret_net") -> dict:
    """R-53：剔除收益前 ``pct`` 笔后的 net（必须仍 > 0）。"""
    if trades is None or not trades.height:
        return {}
    t = trades.filter(pl.col(col).is_not_null()).sort(col, descending=True)
    n = t.height
    if n < 3:
        return {"笔数": n, "原始net%": float(t[col].mean() * 100),
                "剔除后net%": None, "结论": "样本不足"}
    k = max(int(round(n * pct)), 1)
    rest = t.slice(k)
    orig = float(t[col].mean() * 100)
    after = float(rest[col].mean() * 100) if rest.height else None
    return {"笔数": n, "剔除笔数": k, "原始net%": orig, "剔除后net%": after,
            "结论": "通过" if (after is not None and after > 0) else "不通过（依赖右尾）"}


def breakpoint_split(trades: pl.DataFrame, cut: str = C.BREAKPOINT,
                     date_col: str = "buy_date") -> pl.DataFrame:
    """R-54：制度断点（2020-08-24）两侧 net 同号。"""
    if trades is None or not trades.height:
        return pl.DataFrame()
    t = trades.filter(pl.col("ret_net").is_not_null()).with_columns(
        pl.col(date_col).cast(pl.Utf8).str.slice(0, 10).alias("_d"))
    rows = []
    for name, sub in (("断点前", t.filter(pl.col("_d") < cut)),
                      ("断点后", t.filter(pl.col("_d") >= cut))):
        rows.append({"分组": name, "笔数": sub.height,
                     "net均值%": float(sub["ret_net"].mean() * 100)
                     if sub.height else None})
    return pl.DataFrame(rows, infer_schema_length=None)


def ceiling(cand: pl.DataFrame, trades: pl.DataFrame,
            cfg: C.Cfg = None, pool_net: float | None = None) -> dict:
    """R-60：``ceiling = mean(ret | p_fill=1, 不限 gap)``，``net/ceiling`` 判读。

    ``ceiling`` 的口径是**全池、不限 gap**（§9.9 公式）。用 ``cand`` 算会错：
    ``cand`` 已经过 gap 规则筛选，算出来的"天花板"是被规则削掉之后的均值，
    不是上界。故优先用 ``pool_net``（全池等权 net 均值，百分数）。

    退回 ``cand`` 时只在**无低 p_fill 样本**的窗口下与全池近似，须标退化。
    """
    if trades is None or not trades.height:
        return {}
    net_v = float(trades.filter(pl.col("ret_net").is_not_null())["ret_net"].mean()) * 100
    src = "全池（不限 gap）"
    n_pool = None
    if pool_net is not None:
        ceil_v = float(pool_net)
    else:
        if cand is None or not cand.height:
            return {}
        t = cand.filter(pl.col("ret_net").is_not_null())
        if not t.height:
            return {}
        ceil_pool = t.filter(pl.col("p_fill") >= 0.8)
        if not ceil_pool.height:
            ceil_pool = t
        ceil_v = float(ceil_pool["ret_net"].mean()) * 100
        n_pool = ceil_pool.height
        src = "候选池（受 gap 规则约束，非真上界）"
    ratio = net_v / ceil_v if abs(ceil_v) > 1e-12 else None
    if ceil_v < C.BREAK_EVEN_RET * 100:
        verdict = "族群不可行（天花板低于成本）"
    elif ratio is None:
        verdict = "无法判读"
    elif ratio >= 1.0:
        verdict = ("策略净收益已达/超过全池均值——选股本身有 α；"
                   "§9.9 公式以全池均值为上界，与 TopK 选择不兼容，比值不可按 70% 解读")
    elif ratio > 0.70:
        verdict = "接近族群上限，停止调参"
    elif ratio < 0.30:
        verdict = "仍有优化空间"
    else:
        verdict = "正常区间（30%–70%）"
    out = {"ceiling%": ceil_v, "net%": net_v, "net/ceiling": ratio,
           "判读": verdict, "口径": src}
    if n_pool is not None:
        out["天花板笔数"] = n_pool
    return out


def fill_vs_nofill(cand: pl.DataFrame) -> pl.DataFrame:
    """R-59 / G24：买得到（``p_fill>=0.8``）vs 买不到（``p_fill<0.2``）收益差。"""
    if cand is None or not cand.height:
        return pl.DataFrame()
    t = cand.filter(pl.col("ret_net").is_not_null())
    if not t.height:
        return pl.DataFrame()
    rows = []
    for name, sub in (("买得到 p_fill>=0.8", t.filter(pl.col("p_fill") >= 0.8)),
                      ("中间 0.2–0.8", t.filter((pl.col("p_fill") >= 0.2)
                                                & (pl.col("p_fill") < 0.8))),
                      ("买不到 p_fill<0.2", t.filter(pl.col("p_fill") < 0.2))):
        rows.append({"分档": name, "笔数": sub.height,
                     "平均收益%": float(sub["ret_net"].mean() * 100)
                     if sub.height else None,
                     "win%": float((sub["ret_net"] > 0).mean() * 100)
                     if sub.height else None})
    return pl.DataFrame(rows, infer_schema_length=None)


def fill_histogram(cand: pl.DataFrame) -> pl.DataFrame:
    """§9.8 成交概率分布（R-57）。"""
    if cand is None or not cand.height:
        return pl.DataFrame()
    p = cand["p_fill"]
    rows = [
        {"档位": "=1（非一字）", "笔数": int((p == 1).sum())},
        {"档位": "0.5–1", "笔数": int(((p >= 0.5) & (p < 1)).sum())},
        {"档位": "0.2–0.5", "笔数": int(((p >= 0.2) & (p < 0.5)).sum())},
        {"档位": "<0.2", "笔数": int(((p > 0) & (p < 0.2)).sum())},
        {"档位": "=0（买不到）", "笔数": int((p <= 0).sum())},
    ]
    out = pl.DataFrame(rows)
    tot = out["笔数"].sum()
    return out.with_columns((pl.col("笔数") / max(tot, 1) * 100).round(2)
                            .alias("占比%"))


def fill_mode_split(cand: pl.DataFrame) -> pl.DataFrame:
    """一字板占比与分型：严格一字 vs 盘中开板（B 类）。"""
    if cand is None or not cand.height or "fill_mode" not in cand.columns:
        return pl.DataFrame()
    g = cand.group_by("fill_mode").agg([
        pl.len().alias("笔数"),
        pl.col("ret_net").mean().alias("平均收益%")])
    return g.with_columns((pl.col("平均收益%") * 100).alias("平均收益%"))


def gap_split(cand: pl.DataFrame) -> pl.DataFrame:
    """§9.9：``gap<=7%`` vs ``gap>7%`` 的收益差（规则天花板）。"""
    if cand is None or not cand.height:
        return pl.DataFrame()
    t = cand.filter(pl.col("ret_net").is_not_null() & pl.col("gap").is_not_null())
    if not t.height:
        return pl.DataFrame()
    rows = []
    for name, sub in (("gap<=7%（入选）", t.filter(pl.col("gap") <= C.GAP_CAP)),
                      ("gap>7%（被规则筛掉）", t.filter(pl.col("gap") > C.GAP_CAP))):
        rows.append({"分组": name, "笔数": sub.height,
                     "平均收益%": float(sub["ret_net"].mean() * 100)
                     if sub.height else None})
    return pl.DataFrame(rows, infer_schema_length=None)


def hold_distribution(trades: pl.DataFrame) -> pl.DataFrame:
    """持有天数分布（§9.8）。"""
    if trades is None or not trades.height:
        return pl.DataFrame()
    t = trades.filter(pl.col("hold_days").is_not_null())
    bins = [(1, 1, "1天"), (2, 2, "2天"), (3, 3, "3天"),
            (4, 5, "4–5天"), (6, 10, "6–10天"), (11, 10 ** 6, ">10天")]
    rows = []
    for lo, hi, name in bins:
        n = int(((t["hold_days"] >= lo) & (t["hold_days"] <= hi)).sum())
        rows.append({"持有天数": name, "笔数": n})
    out = pl.DataFrame(rows)
    return out.with_columns((pl.col("笔数") / max(t.height, 1) * 100).round(2)
                            .alias("占比%"))


def exit_reason_counts(trades: pl.DataFrame) -> pl.DataFrame:
    if trades is None or not trades.height:
        return pl.DataFrame()
    return (trades.group_by("exit_reason").agg(pl.len().alias("笔数"))
            .sort("笔数", descending=True))


def locked_stats(trades: pl.DataFrame) -> dict:
    """LOCKED / LOCKED_UP 占比（§9.8）。"""
    if trades is None or not trades.height:
        return {}
    t = trades
    n = t.height
    return {
        "LOCKED笔数": int((t["locked_days"] > 0).sum()) if "locked_days" in t.columns else 0,
        "LOCKED总天数": int(t["locked_days"].sum()) if "locked_days" in t.columns else 0,
        "LOCKED_UP笔数": int((t["locked_up_days"] > 0).sum())
        if "locked_up_days" in t.columns else 0,
        "LOCKED_UP总天数": int(t["locked_up_days"].sum())
        if "locked_up_days" in t.columns else 0,
        "占比%": ((t["locked_days"] > 0).sum() / n * 100) if n else None,
    }


def d0_loss_stats(trades: pl.DataFrame) -> dict:
    """D0 不可卖损失（G11b 披露项）。"""
    if trades is None or not trades.height or "d0_loss" not in trades.columns:
        return {}
    t = trades.filter(pl.col("d0_loss").is_not_null())
    if not t.height:
        return {"D0跌破笔数": 0}
    return {"D0跌破笔数": t.height,
            "D0平均损失%": float(t["d0_loss"].mean() * 100),
            "D0占比%": t.height / trades.height * 100}


def dropped_stats(dropped: pl.DataFrame) -> pl.DataFrame:
    """§9.8 份额约束损耗：被放弃信号的事后收益。"""
    if dropped is None or not dropped.height:
        return pl.DataFrame()
    cols = [c for c in ("drop_reason",) if c in dropped.columns]
    if not cols:
        return pl.DataFrame()
    aggs = [pl.len().alias("笔数")]
    if "ret_net" in dropped.columns:
        aggs.append(pl.col("ret_net").mean().alias("事后平均收益%"))
    out = dropped.group_by(cols).agg(aggs).sort("笔数", descending=True)
    if "事后平均收益%" in out.columns:
        out = out.with_columns((pl.col("事后平均收益%") * 100).alias("事后平均收益%"))
    return out


def slot_usage(slots: pl.DataFrame) -> dict:
    if slots is None or not slots.height:
        return {}
    occ = slots["占用率"]
    return {"平均占用率%": float(occ.mean() * 100),
            "占用率>80%天数占比%": float((occ > 0.8).mean() * 100),
            "最大占用率%": float(occ.max() * 100)}


def bootstrap_ci(trades: pl.DataFrame, n: int = C.BOOTSTRAP_N,
                 seed: int = 0) -> dict:
    """按笔 bootstrap 的 95% 区间（下界须 > 0）。"""
    if trades is None or not trades.height:
        return {}
    r = trades.filter(pl.col("ret_net").is_not_null())["ret_net"].to_numpy()
    if r.size < 5:
        return {"笔数": int(r.size), "结论": "样本不足"}
    rng = np.random.default_rng(seed)
    means = np.array([r[rng.integers(0, r.size, r.size)].mean() for _ in range(n)])
    return {"笔数": int(r.size), "net均值%": float(r.mean() * 100),
            "95%下界%": float(np.percentile(means, 2.5) * 100),
            "95%上界%": float(np.percentile(means, 97.5) * 100),
            "结论": "通过" if np.percentile(means, 2.5) > 0 else "不通过（下界<=0）"}
