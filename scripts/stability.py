"""超额的稳定性与容量检验。

前序结论（``scripts/robustness.py``）：修方向后 TopK vs 全池超额 +0.307%、
t=3.70，K 敏感性、gap 带敏感性、分年（6/7）、剔除极端日全部通过。

本脚本补三个更要紧的问题：

1. **超额是否随时间衰减**？用 3 年滚动窗口，看会不会像很多因子那样
   逐年变弱。若是，说明它在「已经反映在价格里」。
2. **容量够不够**？策略是 N_SLOTS=5、每天最多 5 仓。要确认：
   * 每日候选数是否总是 ≥5（否则仓位填不满）；
   * 如果限制只买「不在涨停价附近」的票（真实可买），超额还剩多少。
3. **换手成本敏感度**：0.35% 是当前假设。若实际滑点更大（打板行情
   流动性差，0.10%/0.15% 可能偏乐观），超额在什么成本下归零。

产物：``reports/stability.csv``
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from limitup import config as C  # noqa: E402
from limitup import factors as fx  # noqa: E402
from limitup import normalize as nz  # noqa: E402

PANEL = f"{C.REPORTS}/_weight_panel.parquet"
OUT = f"{C.REPORTS}/stability.csv"
DIMS = ["D2_turn", "D3_sector", "D4_position", "D5_character"]

DIR_FIX = {"F09": +1, "F10": +1, "F11": +1, "F13": -1, "F15": -1, "F16": +1,
           "F17": -1, "F18a": -1, "F18b": +1, "F19": +1, "F20": +1,
           "F21": +1, "F22": +1, "F23": -1}
INNER = {"D3_sector": {"F13": 0.35, "F14": 0.30, "F15": 0.20, "F16": 0.15},
         "D5_character": {"F21": 0.30, "F22": 0.45, "F23": 0.25}}


def nw_t(x: np.ndarray, lag: int = C.NW_LAG) -> float:
    x = np.asarray(x, dtype=float)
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


def load() -> pl.DataFrame:
    p = pl.read_parquet(PANEL)
    eps = C.PRICE_EPS
    p = p.with_columns(
        ~((pl.col("open_1") >= pl.col("limit_px_1") - eps)
          & (pl.col("low_1") >= pl.col("limit_px_1") - eps)).alias("_buy"))
    p = p.filter(pl.col("_buy") & pl.col("L_tradable").is_not_null()
                 & pl.col("gap").is_not_null())
    p = p.with_columns(
        (pl.col("gap").rank("average").over("_ds") / pl.len().over("_ds")).alias("_gp"),
        # 距涨停价的溢价：>0 表示 T+1 开盘已高于涨停（不可能成交），
        # 这里用 open_1/limit_px_1-1 衡量「开盘离涨停多近」
        (pl.col("open_1") / pl.col("limit_px_1") - 1).alias("_prem"))

    parts = []
    for g in p.partition_by("_ds", as_dict=True).values():
        cols = {}
        for f, d in DIR_FIX.items():
            if f in g.columns:
                cols[f"z_{f}"] = nz.z_from_rank(g[f].cast(pl.Float64).to_numpy(), d)
        parts.append(pl.concat([g, pl.DataFrame(cols).with_columns(
            pl.all().fill_nan(None))], how="horizontal"))
    z = pl.concat(parts, how="diagonal_relaxed")

    out = {}
    for dim, comps in fx.DIM_FACTORS.items():
        if dim not in DIMS:
            continue
        inner = INNER.get(dim)
        avail = [f"z_{f}" for f in comps if f"z_{f}" in z.columns]
        if not avail:
            continue
        num = den = None
        for c in avail:
            w = inner.get(c[2:], 1.0) if inner else 1.0
            t = pl.col(c).fill_null(0.0) * w
            m = pl.col(c).is_not_null().cast(pl.Float64) * w
            num = t if num is None else num + t
            den = m if den is None else den + m
        out[dim] = num / den
    z = z.with_columns([v.alias(k) for k, v in out.items()])
    s = None
    for d in DIMS:
        if d not in z.columns:
            continue
        t = pl.col(d).fill_null(0.0)
        s = t if s is None else s + t
    z = z.with_columns(s.alias("_s"))
    return z.filter((pl.col("gap").abs() <= C.GAP_CAP)
                    & (pl.col("_gp") >= C.GAP_Q_LOW)
                    & (pl.col("_gp") <= C.GAP_Q_HIGH))


def excess_df(df: pl.DataFrame, k: int, lab: str = "L_tradable") -> tuple[np.ndarray, pl.DataFrame]:
    """返回逐日超额数组与 TopK 明细。"""
    q = df.filter(pl.col("_s").is_not_null() & pl.col(lab).is_not_null())
    if q["_ds"].n_unique() < 5:
        return np.array([]), pl.DataFrame()
    top = (q.sort("_s", descending=True, nulls_last=True)
           .group_by("_ds", maintain_order=True).head(k))
    a = top.group_by("_ds").agg(pl.col(lab).mean().alias("t")).sort("_ds")
    b = q.group_by("_ds").agg(pl.col(lab).mean().alias("p")).sort("_ds")
    j = a.join(b, on="_ds")
    return j["t"].to_numpy() - j["p"].to_numpy(), top


def main() -> None:
    p = load()
    print(f"样本 {p.height} 条 / {p['_ds'].n_unique()} 天\n")
    rows = []

    # ---------- 1. 滚动窗口 ----------
    print("=== 1 滚动 3 年窗口（K=5）===")
    yrs = sorted(p["date"].dt.year().unique().to_list())
    for i in range(len(yrs) - 2):
        y0, y1 = yrs[i], yrs[i + 2]
        q = p.filter((pl.col("date").dt.year() >= y0)
                     & (pl.col("date").dt.year() <= y1))
        d, top = excess_df(q, 5)
        if not d.size:
            continue
        r = top["L_tradable"].to_numpy() - C.COST_ROUND_TRIP
        rows.append({"检验": "滚动3年", "参数": f"{y0}-{y1}", "天数": int(q["_ds"].n_unique()),
                     "TopK净%": round(float(r.mean() * 100), 3),
                     "超额%": round(float(d.mean() * 100), 3),
                     "t": round(nw_t(d), 2)})
        print(f"  {y0}-{y1} 天数={q['_ds'].n_unique():4d} "
              f"TopK净%={r.mean()*100:+.3f} 超额%={d.mean()*100:+.3f} t={nw_t(d):+.2f}")

    # ---------- 2. 容量 ----------
    print("\n=== 2 容量：每日候选数与仓位填充 ===")
    cnt = (p.group_by("_ds").agg(pl.col("_s").is_not_null().sum().alias("n"))
           .sort("_ds"))
    for th in (1, 3, 5, 10, 20):
        ok = int((cnt["n"] >= th).sum())
        print(f"  候选 ≥{th:2d} 只的天数 {ok}/{cnt.height} = {ok/cnt.height*100:5.1f}%")

    # 注意：不能用 open_1/limit_px_1 做「可买性收紧」——分子分母都是 T+1 的价，
    # 恒 ≤0，五个阈值全等价（本脚本初版就踩了这个坑）。可买性真正取决于
    # T+1 是否一字板，而一字板已在 load() 里被 ``_buy`` 剔除。
    # 所以这里只统计 TopK 里「最接近一字」的比例，作为流动性风险披露。
    print("\n=== 3 TopK 的流动性风险（T+1 开盘距涨停的溢价分布）===")
    _, top = excess_df(p, 5)
    prem = top["_prem"].to_numpy()
    for q_ in (10, 25, 50, 75, 90):
        v = np.percentile(prem, q_)
        rows.append({"检验": "TopK溢价分位", "参数": f"P{q_}", "天数": None,
                     "TopK净%": None, "超额%": round(float(v * 100), 3), "t": None})
        print(f"  溢价 P{q_:02d} = {v*100:+.2f}%")
    near = float((prem > -0.01).mean() * 100)
    print(f"  TopK 中「开盘距涨停 <1%」占比 {near:.1f}%  "
          f"（这批票买入时可能已封板，实际成交概率低）")
    rows.append({"检验": "TopK近涨停占比", "参数": "<1%", "天数": None,
                 "TopK净%": None, "超额%": round(near, 1), "t": None})

    # ---------- 4. 成本敏感度 ----------
    print("\n=== 4 成本敏感度（K=5，看超额在多高成本下归零）===")
    d, top = excess_df(p, 5)
    g = top["L_tradable"].to_numpy()          # 毛收益
    pool_m = (p.group_by("_ds").agg(pl.col("L_tradable").mean())["L_tradable"]
              .to_numpy().mean())
    for cost in (0.0035, 0.005, 0.008, 0.010, 0.015, 0.020):
        net = g.mean() - cost
        rows.append({"检验": "成本", "参数": f"{cost:.2%}",
                     "TopK净%": round(float(net * 100), 3),
                     "超额%": round(float((g.mean() - cost - (pool_m - cost)) * 100), 3),
                     "t": None})
        print(f"  成本 {cost:5.2%}  TopK净%={net*100:+.3f}  "
              f"(超额与成本无关，恒 {((g.mean()-pool_m))*100:+.3f})")

    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(OUT)
    print(f"\n写入 {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
