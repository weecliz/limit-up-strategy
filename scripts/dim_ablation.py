"""维度消融与权重网格：D2–D5 的 alpha 究竟来自哪里。

用户原始问题：各因子的评分权重是否合理。前面已证明「权重怎么调都救不了
绝对亏损」，但**相对超额**确实存在。本脚本回答剩下的问题：

1. 留一维度出（leave-one-dim-out）：去掉哪个维度损失最大 → 谁的贡献最大
2. 单维度单独选股：哪个维度自己能选出超额
3. 权重网格搜索（单纯形、步长 0.10），**只在训练段搜、在验证/样本外报**
   ——若最优权重随段漂移，说明权重不可定

标签：``L_tradable``（合法）。评分为当日截面 rank 后加权，TopK 相对同日全池。

产物：``reports/dim_ablation.csv``
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from limitup import config as C, factors as fx, normalize as nz  # noqa: E402

PANEL = f"{C.REPORTS}/_weight_panel.parquet"
OUT = f"{C.REPORTS}/dim_ablation.csv"
LAB = "L_tradable"
DIMS = ["D2_turn", "D3_sector", "D4_position", "D5_character"]

DIR_FIX = {"F09": +1, "F10": +1, "F11": +1, "F13": -1, "F15": -1, "F16": +1,
           "F17": -1, "F18a": -1, "F18b": +1, "F19": +1, "F20": +1,
           "F21": +1, "F22": +1, "F23": -1}
INNER = {"D3_sector": {"F13": 0.35, "F14": 0.30, "F15": 0.20, "F16": 0.15},
         "D5_character": {"F21": 0.30, "F22": 0.45, "F23": 0.25}}

PRIOR = {"D2_turn": 0.15, "D3_sector": 0.20, "D4_position": 0.10, "D5_character": 0.15}
SEGS = [("训练 2020-2022", 2020, 2022),
        ("验证 2023-2024", 2023, 2024),
        ("样本外 2025-2026", 2025, 2026)]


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
          & (pl.col("low_1") >= pl.col("limit_px_1") - eps)).alias("_buy"),
        (pl.col("gap").rank("average").over("_ds") / pl.len().over("_ds")).alias("_gp"),
    ).filter(pl.col("_buy") & pl.col(LAB).is_not_null()
             & pl.col("gap").is_not_null()
             & (pl.col("gap").abs() <= C.GAP_CAP)
             & (pl.col("_gp") >= C.GAP_Q_LOW) & (pl.col("_gp") <= C.GAP_Q_HIGH))

    parts = []
    for g in p.partition_by("_ds", as_dict=True).values():
        cols = {}
        for f, d in DIR_FIX.items():
            if f in g.columns:
                cols[f"z_{f}"] = nz.z_from_rank(
                    g[f].cast(pl.Float64).to_numpy(), d)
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
            den = m if den is None else m + den
        out[dim] = num / den
    return z.with_columns([v.alias(k) for k, v in out.items()])


def excess(df: pl.DataFrame, w: dict[str, float], k: int = 5) -> tuple[float, float, int]:
    """按权重合成评分，返回 (超额%, NW t, 天数)。"""
    tot = sum(w.values())
    if tot <= 0:
        return float("nan"), float("nan"), 0
    s = None
    for d, wt in w.items():
        if wt == 0 or d not in df.columns:
            continue
        t = (pl.col(d).fill_null(0.0) * (wt / tot))
        s = t if s is None else s + t
    if s is None:
        return float("nan"), float("nan"), 0
    q = df.with_columns(s.alias("_s2")).filter(pl.col("_s2").is_not_null())
    if q["_ds"].n_unique() < 5:
        return float("nan"), float("nan"), 0
    top = (q.sort("_s2", descending=True, nulls_last=True)
           .group_by("_ds", maintain_order=True).head(k))
    a = top.group_by("_ds").agg(pl.col(LAB).mean().alias("t")).sort("_ds")
    b = q.group_by("_ds").agg(pl.col(LAB).mean().alias("p")).sort("_ds")
    j = a.join(b, on="_ds")
    d = j["t"].to_numpy() - j["p"].to_numpy()
    return float(d.mean() * 100), nw_t(d), int(j.height)


def main() -> None:
    p = load()
    print(f"样本 {p.height} 条 / {p['_ds'].n_unique()} 天（gap Q{int(C.GAP_Q_LOW*100)}-"
          f"{int(C.GAP_Q_HIGH*100)}）\n")
    rows = []

    def seg(df: pl.DataFrame, name: str) -> pl.DataFrame:
        y0, y1 = {"训练 2020-2022": (2020, 2022), "验证 2023-2024": (2023, 2024),
                  "样本外 2025-2026": (2025, 2026)}[name]
        return df.filter((pl.col("date").dt.year() >= y0)
                         & (pl.col("date").dt.year() <= y1))

    # ---------- 1 基准 ----------
    print("=== 1 基准（先验权重 / 四维等权）===")
    eq = {d: 1.0 for d in DIMS}
    for name, df in [("全样本", p)] + [(s, seg(p, s)) for s, _, _ in SEGS]:
        e1, t1, n1 = excess(df, PRIOR)
        e2, t2, _ = excess(df, eq)
        print(f"  {name:14s} 先验 超额{e1:+7.3f}% t={t1:+6.2f} | "
              f"等权 超额{e2:+7.3f}% t={t2:+6.2f}  天数={n1}")
        rows.append({"检验": "基准", "方案": f"{name}/先验",
                     "超额%": round(e1, 3), "t": round(t1, 2), "天数": n1})
        rows.append({"检验": "基准", "方案": f"{name}/等权",
                     "超额%": round(e2, 3), "t": round(t2, 2), "天数": n1})

    # ---------- 2 留一维度出 ----------
    print("\n=== 2 留一维度出（等权，全样本）===")
    base_e, base_t, _ = excess(p, eq)
    print(f"  四维全用 超额{base_e:+7.3f}% t={base_t:+6.2f}")
    for drop in DIMS:
        w = {d: (0.0 if d == drop else 1.0) for d in DIMS}
        e, t, n = excess(p, w)
        print(f"  去掉 {drop:12s} 超额{e:+7.3f}% t={t:+6.2f}  "
              f"损失{base_e-e:+7.3f}pp")
        rows.append({"检验": "留一维度出", "方案": f"去{drop}",
                     "超额%": round(e, 3), "t": round(t, 2), "天数": n,
                     "损失pp": round(base_e - e, 3)})

    # ---------- 3 单维度 ----------
    print("\n=== 3 单维度单独选股（全样本）===")
    for d in DIMS:
        w = {x: (1.0 if x == d else 0.0) for x in DIMS}
        e, t, n = excess(p, w)
        print(f"  仅 {d:12s} 超额{e:+7.3f}% t={t:+6.2f}")
        rows.append({"检验": "单维度", "方案": f"仅{d}",
                     "超额%": round(e, 3), "t": round(t, 2), "天数": n})

    # ---------- 4 权重网格：训练段搜、各段报 ----------
    print("\n=== 4 权重网格（步长 0.10，训练段 2020-2022 精选，其余为样本外）===")
    tr = seg(p, "训练 2020-2022")
    va = seg(p, "验证 2023-2024")
    oo = seg(p, "样本外 2025-2026")
    best = []
    grid = []
    for a, b, c in itertools.product(range(11), repeat=3):
        if a + b + c > 10:
            continue
        d = 10 - a - b - c
        w = {"D2_turn": a / 10, "D3_sector": b / 10,
             "D4_position": c / 10, "D5_character": d / 10}
        if sum(w.values()) == 0:
            continue
        e, t, _ = excess(tr, w)
        grid.append((e, t, w))
    grid.sort(key=lambda x: -x[0])
    print(f"  训练段共 {len(grid)} 组权重，最优 5 组：")
    for e, t, w in grid[:5]:
        ev_, tv, _ = excess(va, w)
        eo, to, _ = excess(oo, w)
        ws = " ".join(f"{k[:2]}={v:.1f}" for k, v in w.items())
        print(f"    {ws}  训练{e:+6.3f}(t{t:+5.2f}) 验证{ev_:+6.3f}(t{tv:+5.2f}) "
              f"样本外{eo:+6.3f}(t{to:+5.2f})")
        rows.append({"检验": "权重网格Top5", "方案": ws, "训练超额%": round(e, 3),
                     "验证超额%": round(ev_, 3), "样本外超额%": round(eo, 3)})
        best.append((e, w))

    # 稳健性：训练段前 20% 的权重，在验证段的平均表现
    k20 = max(1, len(grid) // 5)
    v_all = [excess(va, w)[0] for _, _, w in grid[:k20]]
    o_all = [excess(oo, w)[0] for _, _, w in grid[:k20]]
    t_mean = float(np.mean([g[0] for g in grid[:k20]]))
    print(f"\n  训练段前 20%（{k20} 组）在验证段均值 {np.mean(v_all):+.3f}% "
          f"（训练段自身 {t_mean:+.3f}% → 衰减 {t_mean-np.mean(v_all):+.3f}pp）")
    print(f"  同批权重在样本外均值 {np.mean(o_all):+.3f}% "
          f"（衰减 {t_mean-np.mean(o_all):+.3f}pp）")
    print(f"  四维等权：训练 {excess(tr, eq)[0]:+.3f}% / 验证 {excess(va, eq)[0]:+.3f}% "
          f"/ 样本外 {excess(oo, eq)[0]:+.3f}%")

    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(OUT)
    print(f"\n写入 {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
