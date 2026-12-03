"""因子方向审计：用 1700 天全样本检验每个因子的真实方向与形状。

为什么必须先做这一步
--------------------
``factors.FACTOR_DIR`` 与 ``normalize.u_shape_z`` 都是**手写先验**：

* ``FACTOR_DIR`` 里 ``+1/-1/0`` 决定归一化时的排序方向；
* ``dir=0`` 的因子走 ``u_shape_z``，把"中间最好（p*=0.5）"当形状写死。

全样本实测（``scripts/weight_study.py``）显示 ``D2_turn`` 的 IC 为
**负**（-0.0172，NW t=-3.04），而 D2 = F09/F10/F11 三个 **都走 U 形**。
本脚本逐因子验证：真实形状是单调还是 U 形、方向对不对、代价有多大。

口径
----
* 标签 ``L_tradable``（可交易），**并逐日去均值**——否则不同交易日的收益
  水平（池子 beta）会淹没截面差异，聚合五分位会全变负数。
* 同时给「全池」与「gap 带内」两版：策略只在 gap 带内交易，两者的因子
  排序可能不同。
* 每个因子额外报「用当前 dir」与「用实测最优 dir」的十分位极差差，
  量化方向写错的代价。

产物
----
``reports/factor_direction.csv``、``reports/factor_direction.md``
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

PANEL = f"{C.REPORTS}/_weight_panel.parquet"
LABEL = "L_tradable"
NQ = 10


def load() -> pl.DataFrame:
    p = pl.read_parquet(PANEL)
    eps = C.PRICE_EPS
    p = p.with_columns(
        ~((pl.col("open_1") >= pl.col("limit_px_1") - eps)
          & (pl.col("low_1") >= pl.col("limit_px_1") - eps)).alias("_buy"))
    p = p.filter(pl.col("_buy") & pl.col(LABEL).is_not_null())
    # 逐日去均值：消掉池子 beta，只留截面差异
    return p.with_columns(
        (pl.col(LABEL) - pl.col(LABEL).mean().over("_ds")).alias("_y"))


def gap_band(p: pl.DataFrame) -> pl.DataFrame:
    """策略实际交易域：|gap|<=7% 且 池内 gap 分位 ∈ [0.20, 0.90]。"""
    return p.filter(
        (pl.col("gap").abs() <= C.GAP_CAP)
        & (pl.col("gap").rank("average").over("_ds")
           / pl.len().over("_ds") >= C.GAP_Q_LOW)
        & (pl.col("gap").rank("average").over("_ds")
           / pl.len().over("_ds") <= C.GAP_Q_HIGH))


def decile(p: pl.DataFrame, col: str) -> np.ndarray:
    """逐日分档 → 各档 ``_y`` 均值（%）。

    二值因子（``F18a/F19/F20`` 等只有 0/1）分不出 10 档，退化为 2 档；
    档数不足 2 返回空数组。
    """
    s = p.filter(pl.col(col).is_not_null())
    nq = NQ if s[col].n_unique() > 3 else 2
    q = s.with_columns(
        (pl.col(col).rank("average").over("_ds") / pl.len().over("_ds") * nq)
        .ceil().clip(1, nq).cast(pl.Int32).alias("_q"))
    m = q.group_by("_q").agg(pl.col("_y").mean()).sort("_q")
    return (m["_y"].to_numpy() * 100) if m.height >= 2 else np.array([])


def shape_of(v: np.ndarray) -> str:
    """按分档形状判：单调 / U / 倒U / 无序。"""
    if v.size < 2:
        return "样本不足"
    if v.size == 2:
        return "二值（见头底差）"
    lo, mid, hi = v[:2].mean(), v[3:7].mean(), v[-2:].mean()
    d = np.diff(v)
    if (d >= -0.02).all():
        return "单调递增"
    if (d <= 0.02).all():
        return "单调递减"
    if lo > mid and hi > mid:
        return "U形"
    if lo < mid and hi < mid:
        return "倒U形"
    return "无序"


def best_dir(v: np.ndarray) -> tuple[int, float]:
    """实测最优方向与对应极差（%）。``+1`` 越大越好、``-1`` 越小越好、
    ``0`` 非单调（取 U 形通道）。"""
    if v.size < 2:
        return +1, 0.0
    if v.size == 2:
        return (+1, float(v[1] - v[0])) if v[1] >= v[0] else (-1, float(v[0] - v[1]))
    up = v[-2:].mean() - v[:2].mean()
    dn = v[:2].mean() - v[-2:].mean()
    mid = v[3:7].mean()
    u = min(v[:2].mean(), v[-2:].mean()) - mid
    if u > max(up, dn):
        return 0, float(u)
    return (+1, float(up)) if up >= dn else (-1, float(dn))


def direction_cost(p: pl.DataFrame, col: str) -> dict:
    """当前 dir 与实测最优 dir 的「头部-底部」差。"""
    s = p.filter(pl.col(col).is_not_null())
    top = (s.with_columns(
        (pl.col(col).rank("average").over("_ds") / pl.len().over("_ds")).alias("_p"))
        .filter(pl.col("_p") > 0.8))
    bot = (s.with_columns(
        (pl.col(col).rank("average").over("_ds") / pl.len().over("_ds")).alias("_p"))
        .filter(pl.col("_p") <= 0.2))
    # 维度列没有先验方向（合成后恒为"越大越好"），按 +1 处理
    cur = fx.FACTOR_DIR.get(col, +1)
    # 上半区（高分位）相对下半区的收益差
    spread = (top["_y"].mean() - bot["_y"].mean()) * 100 if bot.height else np.nan
    return {"头部减底部%": float(spread), "当前dir": cur,
            "当前dir是否赚钱": None if cur == 0 else
            bool((spread > 0) == (cur > 0))}


def main() -> None:
    p = load()
    pb = gap_band(p)
    print(f"全池 {p.height} 条 / gap带内 {pb.height} 条")

    cols = [c for c in fx.FACTOR_DESC if c in p.columns]
    cols += ["D2_turn", "D3_sector", "D4_position", "D5_character"]
    rows = []
    for c in cols:
        v_all = decile(p, c)
        v_band = decile(pb, c)
        bd, gain = best_dir(v_band if v_band.size else v_all)
        ic_all = []
        for g in p.filter(pl.col(c).is_not_null()).partition_by("_ds", as_dict=True).values():
            if g.height >= 10:
                x = ev.spearman(g[c].cast(pl.Float64).to_numpy(),
                                g["_y"].cast(pl.Float64).to_numpy())
                if np.isfinite(x):
                    ic_all.append(x)
        dc = direction_cost(pb if pb.height else p, c)
        rows.append({
            "因子": c,
            "说明": fx.FACTOR_DESC.get(c, c),
            "当前dir": fx.FACTOR_DIR.get(c),
            "实测dir": bd,
            "实测形状": shape_of(v_band if v_band.size else v_all),
            "IC_去均值": round(float(np.mean(ic_all)), 4) if ic_all else None,
            "头底差%": round(dc["头部减底部%"], 3),
            "当前方向可用": dc["当前dir是否赚钱"],
            "实测最优极差%": round(gain, 3),
            "全池十分位": " ".join(f"{x:+.2f}" for x in v_all),
            "带内十分位": " ".join(f"{x:+.2f}" for x in v_band),
        })

    t = pl.DataFrame(rows)
    t.write_csv(f"{C.REPORTS}/factor_direction.csv")
    # 方向写错的因子单独列
    wrong = t.filter(pl.col("当前方向可用") == False)  # noqa: E712
    print("\n=== 方向写错（当前 dir 在头底差上亏钱）===")
    for r in wrong.iter_rows(named=True):
        cur = r["当前dir"]
        cur_s = "合成" if cur is None else f"{cur:+d}"
        print(f"  {r['因子']:6s} 当前dir={cur_s} 实测dir={r['实测dir']:+d} "
              f"头底差={r['头底差%']:+.3f}% IC={r['IC_去均值']:+.4f} "
              f"{r['说明']}")
        print(f"       全池: {r['全池十分位']}")
        print(f"       带内: {r['带内十分位']}")
    print(f"\n写错 {wrong.height} / {t.height} 个")
    print(f"写入 {C.REPORTS}/factor_direction.csv")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
