"""两条主要结论的稳健性检验。

要检验的结论
------------
1. **打分有超额**：修方向后 TopK vs 同日全池，超额 +0.235%~+0.272%，
   NW t=2.88~3.73（`scripts/walkforward.py` §4.3）。
2. **低 gap + T+1 收盘卖是唯一正期望**：全期 net +0.213%，6/7 年为正。

检验方式
--------
对结论 1：
  * K 敏感性（3/5/10/20）——如果只有某一个 K 显著，可能是偶然；
  * gap 带敏感性（Q0-90 / Q20-90 / Q40-90）——超额是否依赖入场带；
  * 分年独立检验——把 7 个年份当 7 次独立试验，看几胜；
  * 剔除极端日（单日收益 >5% 的样本日）——排除少数日子撑起来的可能。

对结论 2：
  * 逐笔分布（不只是均值，看中位、左尾）；
  * 每年独立；
  * 加入评分后是否还有增量；
  * 容量约束（N_SLOTS=5 时每日最多 5 个仓位，这里是 K≤5 已满足，
    但要确认「有票的天数」比例，评估资金闲置）。

产物：``reports/robustness.csv``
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
OUT = f"{C.REPORTS}/robustness.csv"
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
    p = p.with_columns((pl.col("gap").rank("average").over("_ds")
                        / pl.len().over("_ds")).alias("_gp"))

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
    # 四维等权（§4.3 里 t 最高的一套）
    s = None
    for d in DIMS:
        if d not in z.columns:
            continue
        t = pl.col(d).fill_null(0.0)
        m = pl.col(d).is_not_null().cast(pl.Float64)
        s = t if s is None else s + t
    return z.with_columns(s.alias("_s"))


def excess(df: pl.DataFrame, k: int, lab: str = "L_tradable") -> dict | None:
    """TopK 逐日收益 vs 同日全池，返回超额均值与 NW t。"""
    q = df.filter(pl.col("_s").is_not_null() & pl.col(lab).is_not_null())
    if q["_ds"].n_unique() < 10:
        return None
    top = (q.sort("_s", descending=True, nulls_last=True)
           .group_by("_ds", maintain_order=True).head(k))
    a = top.group_by("_ds").agg(pl.col(lab).mean().alias("t")).sort("_ds")
    b = q.group_by("_ds").agg(pl.col(lab).mean().alias("p")).sort("_ds")
    j = a.join(b, on="_ds")
    d = j["t"].to_numpy() - j["p"].to_numpy()
    r = top[lab].to_numpy() - C.COST_ROUND_TRIP
    return {"天数": int(j.height), "笔数": int(top.height),
            "TopK净%": round(float(r.mean() * 100), 3),
            "全池净%": round(float((b["p"].to_numpy().mean()
                                 - C.COST_ROUND_TRIP) * 100), 3),
            "超额%": round(float(d.mean() * 100), 3),
            "t": round(nw_t(d), 2)}


def main() -> None:
    p = load()
    print(f"样本 {p.height} 条 / {p['_ds'].n_unique()} 天\n")
    rows = []

    # ---------- 结论 1：打分超额 ----------
    print("=== 结论1a：K 敏感性（gap Q20-90，四维等权）===")
    base = p.filter((pl.col("gap").abs() <= C.GAP_CAP)
                    & (pl.col("_gp") >= C.GAP_Q_LOW)
                    & (pl.col("_gp") <= C.GAP_Q_HIGH))
    for k in (3, 5, 10, 20, 50):
        r = excess(base, k)
        if r:
            rows.append({"检验": "K敏感性", "参数": f"K={k}", **r})
            print(f"  K={k:2d}  {r}")

    print("\n=== 结论1b：gap 带敏感性（K=5）===")
    bands = [("Q0-90", 0.0, 0.90), ("Q20-90", 0.20, 0.90),
             ("Q40-90", 0.40, 0.90), ("Q0-70", 0.0, 0.70),
             ("Q0-50", 0.0, 0.50), ("Q0-30", 0.0, 0.30)]
    for name, lo, hi in bands:
        q = p.filter((pl.col("gap").abs() <= C.GAP_CAP)
                     & (pl.col("_gp") >= lo) & (pl.col("_gp") <= hi))
        r = excess(q, 5)
        if r:
            rows.append({"检验": "gap带", "参数": name, **r})
            print(f"  {name:8s} {r}")

    print("\n=== 结论1c：分年（gap Q20-90，K=5）===")
    wins = 0
    tot = 0
    for y in range(2020, 2027):
        q = base.filter(pl.col("date").dt.year() == y)
        r = excess(q, 5)
        if r:
            tot += 1
            wins += 1 if r["超额%"] > 0 else 0
            rows.append({"检验": "分年", "参数": str(y), **r})
            print(f"  {y}  {r}")
    print(f"  -> 超额为正的年份：{wins}/{tot}")

    print("\n=== 结论1d：剔除极端日（单日池均值 |.|>5%）===")
    dm = (base.group_by("_ds").agg(pl.col("L_tradable").mean().alias("m"))
          .filter(pl.col("m").abs() <= 0.05)["_ds"])
    q = base.filter(pl.col("_ds").is_in(dm))
    r = excess(q, 5)
    if r:
        rows.append({"检验": "剔极端日", "参数": f"剔除{base['_ds'].n_unique()-q['_ds'].n_unique()}天", **r})
        print(f"  {r}")

    # ---------- 结论 2：低 gap + T+1 卖出 ----------
    print("\n=== 结论2：低 gap（Q0-30）+ T+1 收盘卖 ===")
    low = p.filter((pl.col("gap").abs() <= C.GAP_CAP) & (pl.col("_gp") <= 0.30)
                   & pl.col("L_fix").is_not_null())
    r = low["L_fix"].to_numpy() - C.COST_ROUND_TRIP
    print(f"  逐笔 n={r.size} 均值% {r.mean()*100:+.3f} 中位% {np.median(r)*100:+.3f} "
          f"胜率% {(r>0).mean()*100:.1f} 5%分位% {np.percentile(r,5)*100:+.2f}")
    rows.append({"检验": "低gap+T+1", "参数": "逐笔",
                 "天数": int(low["_ds"].n_unique()), "笔数": int(r.size),
                 "TopK净%": round(float(r.mean() * 100), 3),
                 "全池净%": None,
                 "超额%": round(float(np.median(r) * 100), 3),
                 "t": None})
    print("  分年：")
    for y in range(2020, 2027):
        s = low.filter(pl.col("date").dt.year() == y)
        if s.height < 200:
            continue
        rr = s["L_fix"].to_numpy() - C.COST_ROUND_TRIP
        print(f"    {y} n={s.height:5d} 均值% {rr.mean()*100:+.3f} "
              f"中位% {np.median(rr)*100:+.3f} 胜率% {(rr>0).mean()*100:4.1f}")
    print("  加入评分是否增量（K=5 TopK vs 该子集全池）：")
    for k in (3, 5, 10):
        rr = excess(low, k, "L_fix")
        if rr:
            rows.append({"检验": "低gap评分增量", "参数": f"K={k}", **rr})
            print(f"    K={k:2d} {rr}")
    # 资金闲置：有票的天数比例
    all_days = p["_ds"].n_unique()
    have = low["_ds"].n_unique()
    print(f"  有票天数 {have}/{all_days} = {have/all_days*100:.1f}%")

    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(OUT)
    print(f"\n写入 {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
