"""最后一个诚实检验：可执行打板口径下，T 日已知的任何因子能翻正吗？

背景
----
`daban_t1_limit.py` 已判定：T+1 挂涨停价被动成交（唯一可执行的打板做法）
33,659 笔，E1 毛 −1.661% / 净 −2.011%，8 年全负，各层全负。

本脚本做穷举：把面板里**所有 T 日收盘可观测**的因子与维度逐个分档，
找出毛收益最高的一组。若连最好的那组也只有零点几个百分点，就说明
这不是参数问题，而是族群本身没有 alpha。

严格口径
--------
* 只用 `date` 当天及之前的数据：F 因子、score、D2–D5、turnover、amount、
  consecutive_limit_ups、strict_one_word、gap 等。
* **不用** `eps` / `gap_hat`（它们依赖 T 日池内排序，是 T 日可知的，
  可以用，但单独看）
* **不用**任何 `open_1/close_1/high_1/low_1/open_2/close_2` 派生特征
*** 唯一例外：`gap`（T+1 竞价涨幅）在实际下打板单时还看不到，但可以
  作为「T+1 开盘后 1 秒内决定是否挂单」的条件，属于合法（T+1 9:25 已知）。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import config as C  # noqa: E402

PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
OUT = r"D:\TSP\打板\logs\daban_factor_scan.log"

EPS = C.LIMIT_EPS
COST = C.DEFAULT.commission * 2 + C.DEFAULT.stamp \
    + C.DEFAULT.buy_slip + C.DEFAULT.sell_slip

# T 日收盘 / T+1 9:25 可观测，无前视
NUM = ["F09", "F10", "F11", "F13", "F15", "F16", "F17", "F18a", "F18b",
       "F19", "F20", "F21", "F22", "F23", "score", "D2_turn", "D3_sector",
       "D4_position", "D5_character", "turnover_rate", "amount",
       "consecutive_limit_ups", "gap", "eps", "float_shares"]


def log(msg: str = "") -> None:
    print(msg, flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def one(x: np.ndarray) -> tuple[int, float, float, float]:
    """返回 (n, 毛均值, t, 胜率)。"""
    x = x[np.isfinite(x)]
    if x.size < 30:
        return x.size, np.nan, np.nan, np.nan
    sd = x.std(ddof=1)
    t = x.mean() / (sd / np.sqrt(x.size)) if sd > 0 else 0.0
    return x.size, float(x.mean()), float(t), float((x > COST).mean())


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()
    p = pl.read_parquet(PANEL)
    base = p.filter(pl.col("is_sealed") & pl.col("limit_px_1").is_not_null()
                    & pl.col("open_2").is_not_null())
    f = base.filter(
        (pl.col("high_1") >= pl.col("limit_px_1") - EPS)
        & ((pl.col("open_1") < pl.col("limit_px_1") - EPS)
            | (pl.col("low_1") < pl.col("limit_px_1") - EPS)))
    f = f.with_columns(
        (pl.col("open_2") * pl.col("f_2")
         / (pl.col("limit_px_1") * pl.col("f_1")) - 1).alias("r"))
    log(f"可成交打板样本 {f.height} 笔；成本 {COST * 100:.3f}%")
    n, m, t, w = one(f["r"].to_numpy().astype(float))
    log(f"全样本：毛 {m * 100:+.3f}% 净 {(m - COST) * 100:+.3f}% "
        f"t {t:+.2f} 胜 {w * 100:.1f}%")

    rows: list[tuple[str, str, int, float, float, float]] = []
    for col in NUM:
        if col not in f.columns:
            continue
        v = f[col].drop_nulls()
        if v.len() < 200:
            continue
        if v.n_unique() <= 4:
            for u in sorted(v.unique().to_list()):
                s = f.filter(pl.col(col) == u)
                n, m, t, w = one(s["r"].to_numpy().astype(float))
                if n >= 30:
                    rows.append((col, f"={u}", n, m, t, w))
            continue
        qs = [v.quantile(q) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
        if len(set(qs)) < 4:
            continue
        b = [-np.inf] + qs + [np.inf]
        for i, (lo, hi) in enumerate(zip(b, b[1:]), 1):
            s = f.filter((pl.col(col) >= lo) & (pl.col(col) < hi))
            n, m, t, w = one(s["r"].to_numpy().astype(float))
            if n >= 30:
                rows.append((col, f"Q{i}", n, m, t, w))

    rows.sort(key=lambda r: -r[3])
    log("\n" + "=" * 96)
    log("毛收益最高的 30 组（T 日已知条件的单因子分档）")
    log("=" * 96)
    log(f"{'因子':16s} {'档':>4s} {'n':>6s} {'毛%':>9s} {'净%':>9s} "
        f"{'t':>7s} {'胜率%':>6s}")
    for col, lvl, n, m, t, w in rows[:30]:
        log(f"{col:16s} {lvl:>4s} {n:6d} {m * 100:+9.3f} "
            f"{(m - COST) * 100:+9.3f} {t:+7.2f} {w * 100:6.1f}")

    log("\n" + "=" * 96)
    log("毛收益最低的 10 组（最该回避的方向）")
    log("=" * 96)
    for col, lvl, n, m, t, w in rows[-10:]:
        log(f"{col:16s} {lvl:>4s} {n:6d} {m * 100:+9.3f} "
            f"{(m - COST) * 100:+9.3f} {t:+7.2f} {w * 100:6.1f}")

    pos = [r for r in rows if r[3] > COST]
    log(f"\n共检验 {len(rows)} 组；毛收益 > 成本({COST * 100:.2f}%) 的组数："
        f"{len(pos)}")
    if pos:
        for col, lvl, n, m, t, w in pos[:15]:
            log(f"  {col} {lvl} n={n} 毛{m * 100:+.3f}% t={t:+.2f}")

    # 两因子组合：在最好的单因子里再叠一层
    log("\n" + "=" * 96)
    log("两因子组合（排名前 6 的单因子 × 全部单因子，取次档）")
    log("=" * 96)
    top6 = []
    seen = set()
    for r in rows:
        if r[0] in seen:
            continue
        seen.add(r[0])
        top6.append(r)
        if len(top6) == 6:
            break
    best: list[tuple[str, int, float, float, float]] = []
    for col1, lvl1, n1, m1, t1, w1 in top6:
        v1 = f[col1].drop_nulls()
        if v1.n_unique() <= 4:
            sub1 = f.filter(pl.col(col1) == lvl1)
        else:
            qs = [v1.quantile(q) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
            idx = int(lvl1[1:]) - 1
            b = [-np.inf] + qs + [np.inf]
            sub1 = f.filter((pl.col(col1) >= b[idx])
                            & (pl.col(col1) < b[idx + 1]))
        for col2 in NUM:
            if col2 == col1 or col2 not in sub1.columns:
                continue
            v2 = sub1[col2].drop_nulls()
            if v2.len() < 150:
                continue
            if v2.n_unique() <= 4:
                for u in sorted(v2.unique().to_list()):
                    s = sub1.filter(pl.col(col2) == u)
                    n, m, t, w = one(s["r"].to_numpy().astype(float))
                    if n >= 30:
                        best.append((f"{col1}{lvl1} & {col2}={u}", n, m, t, w))
                continue
            qs = [v2.quantile(q) for q in (0.25, 0.5, 0.75)]
            b = [-np.inf] + qs + [np.inf]
            for i in range(4):
                s = sub1.filter((pl.col(col2) >= b[i])
                                & (pl.col(col2) < b[i + 1]))
                n, m, t, w = one(s["r"].to_numpy().astype(float))
                if n >= 30:
                    best.append((f"{col1}{lvl1} & {col2}Q{i + 1}",
                                 n, m, t, w))
    best.sort(key=lambda r: -r[2])
    for nm, n, m, t, w in best[:20]:
        log(f"  {nm:44s} n={n:5d} 毛{m * 100:+8.3f}% "
            f"净{(m - COST) * 100:+8.3f}% t={t:+6.2f} 胜{w * 100:5.1f}%")
    p2 = [r for r in best if r[2] > COST]
    log(f"\n两因子组合共 {len(best)} 组；毛 > 成本：{len(p2)} 组")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
