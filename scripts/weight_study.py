"""因子/维度权重研究：用 1700 天日线全样本校准权重，12 天分钟窗口只验 D1。

为什么不在 12 天窗口上直接调参
------------------------------
``kline_minute`` 全市场覆盖只有 2026-11-17 ~ 12-02 共 12 天（见
``scripts/_minute_cov.py`` 的盘点），策略只有 9 笔。在这个样本上搜权重就是
过拟合，与 AGENTS.md §11.4「样本不足时不要调参」直接冲突。

本脚本的口径分离
----------------
1. **因子/维度 IC**：用日线 1702 天、11.8 万条封板样本，标签 ``L_fix``
   （R-47：因子检验只用 ``L_fix``）。这是**能定权重**的部分。
2. **组合回测**：TopK by score + E0（T+1 开盘买 / T+2 收盘卖），同样跑全
   历史，用来验证权重改动是否真的换成钱。
3. **D1 封板维度**：只有 12 天分钟线，单独出表，只作观察不作定权依据。

已知偏差（必须随结论一起读）
----------------------------
* ``F13/F14/F15/F16`` 用同花顺概念的**当前快照**，无生效日 → 板块维度在
  历史回测里含前视。所有涉及 D3 的权重结论都单独出一版「去 D3」对照。
* 日线口径没有 ``p_fill``：一字板用「开盘即涨停且全天未开」判定为买不到，
  直接从候选里跳过。这与生产链路的 ``QUEUE_DISCOUNT`` 分支不同，方向偏保守。
* 未接 ``eps``（gap_hat）过滤，只做 ``gap_q`` 带 + ``|gap|<=7%``。生产链路
  多一层 eps 过滤，故本脚本的净收益**不可**与 11 天窗口的 9 笔直接比。

产物
----
``reports/_weight_panel.parquet``  逐样本面板（因子 + 维度分 + 标签）
``reports/weight_study_*.csv``     各分析表（中文列名 + BOM）
``reports/weight_study.md``        结论文档
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from limitup import config as C  # noqa: E402
from limitup import data_loader as dl  # noqa: E402
from limitup import factors as fx  # noqa: E402
from limitup import labels as lb  # noqa: E402
from limitup import normalize as nz  # noqa: E402
from limitup import scoring as sc  # noqa: E402

REPORTS = C.REPORTS
PANEL = f"{REPORTS}/_weight_panel.parquet"

DIMS = ["D2_turn", "D3_sector", "D4_position", "D5_character"]
DIM_SHORT = {"D2_turn": "D2", "D3_sector": "D3", "D4_position": "D4",
             "D5_character": "D5", "D1_seal": "D1"}
COST = C.COST_ROUND_TRIP

# 因子 → 维度
F2DIM = {f: d for d, fs in fx.DIM_FACTORS.items() for f in fs}


def log(msg: str) -> None:
    print(msg, flush=True)


# ------------------------------------------------------------------ 面板
def build_panel(force: bool = False) -> pl.DataFrame:
    """逐年在「上一年 + 本年」的切片上建因子，只留封板样本。

    全量 800 万行一次做归一化会吃掉 2.5 GB+（本机空闲 12 GB），年切片
    同时保证 F09 的 20 日、D5 的 250 日滚动窗口有足够历史。
    """
    if os.path.exists(PANEL) and not force:
        p = pl.read_parquet(PANEL)
        log(f"复用面板缓存 {PANEL}：{p.height} 行 / "
            f"{p['date'].n_unique()} 天")
        return p

    t0 = time.time()
    daily = lb.add_forward_fields(dl.load_daily(None))
    log(f"日线 {daily.height} 行 / {daily['symbol'].n_unique()} 只 / "
        f"{daily['date'].n_unique()} 天，{time.time() - t0:.0f}s")

    keep = (["symbol", "date", "_ds", "consecutive_limit_ups", "turnover_rate",
             "L_fix", "L_tradable", "gap", "open_1", "low_1", "limit_px_1"]
            + list(fx.FACTOR_DESC) + DIMS)

    parts = []
    for y in sorted(daily["date"].dt.year().unique().to_list()):
        ty = time.time()
        lo = pl.lit(f"{y - 1}-01-01").str.to_date()
        y1 = pl.lit(f"{y}-12-31").str.to_date()
        sub = daily.filter((pl.col("date") >= lo) & (pl.col("date") <= y1))
        f = fx.build_all(sub, {})
        del sub
        factors = fx.available_factors(f)
        z = nz.zscore_frame(f, factors)
        z = nz.dimension_scores(z)
        z = z.with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10)
                           .alias("_ds"))
        avail = [c for c in keep if c in z.columns]
        pool = z.filter(
            (pl.col("date") >= pl.lit(f"{y}-01-01").str.to_date())
            & pl.col("is_sealed")
            & pl.col("L_fix").is_not_null()
        ).select(avail)
        parts.append(pool)
        log(f"  {y}: {pool.height} 条（因子 {len(factors)} 个），"
            f"{time.time() - ty:.0f}s")
        del f, z, pool

    p = pl.concat(parts, how="diagonal_relaxed")
    p.write_parquet(PANEL)
    log(f"面板 {p.height} 行 × {p.width} 列 → {PANEL}，"
        f"总耗时 {time.time() - t0:.0f}s")
    return p


def add_buyable(p: pl.DataFrame) -> pl.DataFrame:
    """一字板判定：开盘即涨停且全天未开 → 买不到，跳过。"""
    eps = C.PRICE_EPS
    return p.with_columns(
        ~((pl.col("open_1") >= pl.col("limit_px_1") - eps)
          & (pl.col("low_1") >= pl.col("limit_px_1") - eps)).alias("_buyable"))


# ------------------------------------------------------------------ IC
def _rank(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), dtype=float)
    r[order] = np.arange(1, len(a) + 1)
    uniq, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq))
    np.add.at(sums, inv, r)
    return (sums / cnt)[inv]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return float("nan")
    xr, yr = _rank(x[m]), _rank(y[m])
    if xr.std() < 1e-12 or yr.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(xr, yr)[0, 1])


def daily_ic(df: pl.DataFrame, col: str, label: str) -> tuple[np.ndarray, int]:
    """逐日截面 Spearman；返回 (逐日 IC 数组, 有效天数)。"""
    ics = []
    for g in df.partition_by("_ds", as_dict=True).values():
        if g.height < 10:
            continue
        ic = spearman(g[col].cast(pl.Float64).to_numpy(),
                      g[label].cast(pl.Float64).to_numpy())
        if np.isfinite(ic):
            ics.append(ic)
    return np.array(ics), len(ics)


def nw_t(x: np.ndarray, lag: int = C.NW_LAG) -> float:
    """Newey-West t（IC 序列有自相关，不能用普通 t 值）。"""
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
    return mu / np.sqrt(var / n) if var > 0 else float("nan")


def ic_table(p: pl.DataFrame, cols: list[str], label: str,
             extra: dict[str, str] | None = None) -> pl.DataFrame:
    rows = []
    for c in cols:
        if c not in p.columns:
            continue
        ics, n = daily_ic(p, c, label)
        if not n:
            continue
        rows.append({
            "对象": extra.get(c, c) if extra else c,
            "IC均值": round(float(ics.mean()), 5),
            "IC中位": round(float(np.median(ics)), 5),
            "NW_t": round(nw_t(ics), 2),
            "IC胜率%": round(float((ics > 0).mean() * 100), 1),
            "IR": round(float(ics.mean() / ics.std()), 3) if ics.std() > 0 else None,
            "有效天数": n,
        })
    return pl.DataFrame(rows)


# ------------------------------------------------------------------ 组合回测
def portfolio(p: pl.DataFrame, weights: dict[str, float], k: int = 5,
              label: str = "L_tradable", gap_band: bool = True,
              name: str = "") -> dict:
    """TopK by score + E0 全样本回测。

    ``weights`` 只含在 ``p`` 里存在的维度，缺失维度自动重分配（与
    ``scoring.compose_score`` 同口径）。
    """
    w = {d: v for d, v in weights.items() if d in p.columns and v > 0}
    if not w:
        return {"组": name, "笔数": 0}
    num, den = None, None
    for d, wd in w.items():
        term = pl.col(d).fill_null(0.0) * wd
        mask = pl.col(d).is_not_null().cast(pl.Float64) * wd
        num = term if num is None else num + term
        den = mask if den is None else den + mask
    q = p.with_columns((num / den).alias("_score"))

    if gap_band:
        q = q.filter(
            (pl.col("gap").abs() <= C.GAP_CAP)
            & (pl.col("gap").rank("average").over("_ds")
               / pl.len().over("_ds") >= C.GAP_Q_LOW)
            & (pl.col("gap").rank("average").over("_ds")
               / pl.len().over("_ds") <= C.GAP_Q_HIGH))
    q = q.filter(pl.col("_buyable") & pl.col(label).is_not_null())
    top = (q.sort("_score", descending=True, nulls_last=True)
           .group_by("_ds", maintain_order=True).head(k))
    if not top.height:
        return {"组": name, "笔数": 0}
    r = top[label].to_numpy().astype(float) - COST
    return {
        "组": name, "笔数": int(r.size),
        "net均值%": round(float(r.mean() * 100), 3),
        "net中位%": round(float(np.median(r) * 100), 3),
        "胜率%": round(float((r > 0).mean() * 100), 1),
        "5%分位%": round(float(np.percentile(r, 5) * 100), 2),
        "年化均值%": round(float(top.group_by("_ds").agg(
            pl.col(label).mean().alias("d")).select(
                (pl.col("d").mean() * 100)).item()), 3),
        "_r": r, "_byday": top.group_by("_ds").agg(
            pl.col(label).mean().alias("d")).sort("_ds"),
    }


def brief(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ------------------------------------------------------------------ 权重方案
def ic_weighted(p: pl.DataFrame, label: str) -> dict[str, float]:
    """按维度 IC 的绝对值归一（只保留 IC 为正的维度）。"""
    ics = {}
    for d in DIMS:
        if d not in p.columns:
            continue
        arr, n = daily_ic(p, d, label)
        ics[d] = float(arr.mean()) if n >= 30 else 0.0
    pos = {d: max(v, 0.0) for d, v in ics.items()}
    s = sum(pos.values())
    return {d: v / s for d, v in pos.items()} if s > 0 else {}


def grid_search(p: pl.DataFrame, label: str, step: float = 0.1,
                k: int = 5, dims: list[str] | None = None) -> pl.DataFrame:
    """单纯形网格搜索：最大化 TopK 组合的 net 均值。

    不用 IC 当目标——IC 是**全池**截面相关，策略只取 TopK；口径不同
    时 IC 最优不等于组合最优（G2 的教训）。
    """
    dims = [d for d in (dims or DIMS) if d in p.columns]
    grid = np.arange(0, 1.0001, step)
    rows = []
    n = 0
    for combo in _simplex(len(dims), grid):
        w = dict(zip(dims, combo))
        r = portfolio(p, w, k=k, label=label, name="")
        if not r.get("笔数"):
            continue
        rows.append({**{DIM_SHORT[d]: round(v, 2) for d, v in w.items()},
                     "net均值%": r["net均值%"], "胜率%": r["胜率%"],
                     "笔数": r["笔数"]})
        n += 1
    return pl.DataFrame(rows).sort("net均值%", descending=True)


def _simplex(n: int, grid: np.ndarray):
    """和为 1 的 n 维网格（含重复步长的所有组合）。"""
    if n == 1:
        for v in grid:
            if abs(v - 1.0) < 1e-9:
                yield (float(v),)
        return
    for v in grid:
        rem = 1.0 - v
        if rem < -1e-9:
            continue
        for tail in _simplex(n - 1, np.arange(0, rem + 1e-9, grid[1] - grid[0])):
            s = sum(tail)
            if abs(s - rem) < 1e-6:
                yield (float(v),) + tail


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["panel", "ic", "port", "grid", "all"])
    ap.add_argument("--force", action="store_true", help="重建面板缓存")
    a = ap.parse_args()

    t0 = time.time()
    p = build_panel(a.force)
    p = add_buyable(p)
    log(f"可买样本 {p['_buyable'].sum()} / {p.height}"
        f"（一字买不到 {(~p['_buyable']).sum()}）")

    if a.stage in ("ic", "all"):
        log("\n=== 单因子 / 维度 IC（标签 L_fix）===")
        cols = [c for c in fx.FACTOR_DESC if c in p.columns] + DIMS
        t = ic_table(p, cols, "L_fix",
                     {**fx.FACTOR_DESC, **{d: DIM_SHORT[d] for d in DIMS}})
        t.write_csv(f"{REPORTS}/weight_study_ic.csv")
        for r in t.iter_rows(named=True):
            log("  " + "  ".join(f"{k}={v}" for k, v in r.items()))

    if a.stage in ("port", "all"):
        log("\n=== 组合回测：当前先验权重 vs 替代方案 ===")
        prior = {d: C.DIM_WEIGHTS[d] for d in DIMS}
        eq = {d: 1.0 for d in DIMS}
        icw = ic_weighted(p, "L_tradable")
        log(f"IC 加权方案：{ {DIM_SHORT[k]: round(v, 3) for k, v in icw.items()} }")
        rows = []
        for nm, w in (("先验（D2.15/D3.20/D4.10/D5.15）", prior),
                      ("四维等权", eq),
                      ("IC 加权", icw),
                      ("只 D2", {"D2_turn": 1.0}),
                      ("只 D3", {"D3_sector": 1.0}),
                      ("只 D4", {"D4_position": 1.0}),
                      ("只 D5", {"D5_character": 1.0})):
            for k in (3, 5, 10):
                r = portfolio(p, w, k=k, name=f"{nm} K={k}")
                rows.append(brief(r))
        t = pl.DataFrame(rows)
        t.write_csv(f"{REPORTS}/weight_study_port.csv")
        for r in t.iter_rows(named=True):
            log("  " + "  ".join(f"{kk}={v}" for kk, v in r.items()))

    if a.stage in ("grid", "all"):
        log("\n=== 单纯形网格（步长 0.1）===")
        for k in (5, 10):
            g = grid_search(p, "L_tradable", step=0.1, k=k)
            g.write_csv(f"{REPORTS}/weight_study_grid_k{k}.csv")
            log(f"K={k} 前 12 名：")
            for r in g.head(12).iter_rows(named=True):
                log("  " + "  ".join(f"{kk}={v}" for kk, v in r.items()))

    log(f"\n总耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
