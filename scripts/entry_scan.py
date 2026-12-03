"""寻找「T+1 买入后 T+2 仍然向上」的合法入场条件。

背景（见 ``reports/20261202_权重回测验证.md`` §5、§10）
------------------------------------------------------
* 标签只能用合法卖出时点：``L_fix2``（T+2 开盘，最早）或
  ``L_tradable``（T+2 收盘，基准）。``L_fix``（T+1 收盘）违反 T+1，禁用。
* 现状：全池 ``L_tradable`` 毛均值 −0.44%，修方向后评分有 +0.31% 超额，
  但绝对仍为负 → 必须找**入场条件**，不是权重。

方法
----
单条件扫描 + 评分交互。每个条件都要在三段上同时报：
训练段（2020–2022）、验证段（2023–2024）、样本外（2025–2026）。
**只有三段同号才记录**——这是防过拟合的最低要求。

条件来源：面板里实际存在的列（不构造新因子，避免前视）。

产物：``reports/entry_scan.csv``
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from limitup import config as C, data_loader as dl, labels as lb  # noqa: E402

PANEL = f"{C.REPORTS}/_weight_panel.parquet"
OUT = f"{C.REPORTS}/entry_scan.csv"
LAB = "L_tradable"     # 合法卖出时点（T+2 收盘）

SEGS = [("训练 2020-2022", 2020, 2022),
        ("验证 2023-2024", 2023, 2024),
        ("样本外 2025-2026", 2025, 2026)]

FACTORS = ["F09", "F10", "F11", "F13", "F15", "F16", "F17", "F18a",
           "F18b", "F19", "F20", "F21", "F22", "F23",
           "D2_turn", "D3_sector", "D4_position", "D5_character"]


def net(x: np.ndarray) -> tuple[float, float, int]:
    x = x[np.isfinite(x)]
    if x.size < 30:
        return float("nan"), float("nan"), int(x.size)
    r = x - C.COST_ROUND_TRIP
    return float(r.mean() * 100), float((r > 0).mean() * 100), int(r.size)


def build() -> pl.DataFrame:
    """从日线全样本起，左连因子面板。

    必须从 ``load_daily`` 起：因子面板只含封板行，在其上 ``shift`` 得到的是
    「上一次封板」而非「上一交易日」，会让前日连板数之类派生列循环论证。
    """
    d = lb.add_forward_fields(dl.load_daily(None)).sort(["symbol", "date"])
    eps = C.PRICE_EPS
    d = d.with_columns([
        pl.col("consecutive_limit_ups").shift(1).over("symbol").alias("_prev_lu"),
        ~((pl.col("open_1") >= pl.col("limit_px_1") - eps)
          & (pl.col("low_1") >= pl.col("limit_px_1") - eps)).alias("_buy"),
    ]).filter(pl.col("is_sealed") & pl.col("_buy")
              & pl.col(LAB).is_not_null() & pl.col("gap").is_not_null()
              & (pl.col("gap").abs() <= C.GAP_CAP))

    f = pl.read_parquet(PANEL)
    keep = [c for c in FACTORS if c in f.columns]
    f = f.select(["symbol", "date"] + keep).unique(["symbol", "date"])
    d = d.join(f, on=["symbol", "date"], how="left")
    return d.with_columns(
        (pl.col("gap").rank("average").over("date") / pl.len().over("date")).alias("_gp"))


def main() -> None:
    p = build()
    print(f"合法可买样本 {p.height} 条 / {p['date'].n_unique()} 天 / "
          f"{p['date'].dt.year().n_unique()} 年\n")
    base = {}
    for name, y0, y1 in SEGS:
        q = p.filter((pl.col("date").dt.year() >= y0) & (pl.col("date").dt.year() <= y1))
        m, w, n = net(q[LAB].to_numpy().astype(float))
        base[name] = (m, w, n)
        print(f"全池基线 {name:16s} net={m:+7.3f}% 胜率={w:4.1f}% n={n}")
    print()

    # 候选条件：(显示名, polars 表达式)
    conds: list[tuple[str, pl.Expr]] = [
        ("gap 分位 <20%", pl.col("_gp") < 0.20),
        ("gap 分位 <30%", pl.col("_gp") < 0.30),
        ("gap 分位 20-90%", (pl.col("_gp") >= 0.20) & (pl.col("_gp") <= 0.90)),
        ("gap 绝对值 <1%", pl.col("gap").abs() < 0.01),
        ("gap 绝对值 <3%", pl.col("gap").abs() < 0.03),
        ("换手率 <5%", pl.col("turnover_rate") < 0.05),
        ("换手率 5-15%", (pl.col("turnover_rate") >= 0.05) & (pl.col("turnover_rate") < 0.15)),
        ("换手率 >20%", pl.col("turnover_rate") > 0.20),
        ("昨0板（首板）", pl.col("_prev_lu").fill_null(0) == 0),
        ("昨1板以上", pl.col("_prev_lu").fill_null(0) >= 1),
        ("评分前 20%", pl.col("_s_rank") <= 0.20),
        ("评分前 10%", pl.col("_s_rank") <= 0.10),
        ("评分后 30%", pl.col("_s_rank") >= 0.70),
        ("F20 昨炸板=1", pl.col("F20") == 1),
        ("F19 反包=1", pl.col("F19") == 1),
        ("F18b 历史高点>0", pl.col("F18b") > 0),
        ("F17 位置低（后30%）", pl.col("_f17_rank") <= 0.30),
        ("F22 上下影线低（后30%）", pl.col("_f22_rank") <= 0.30),
    ]

    # 计算评分与部分因子的当日分位（用旧面板 D 列构造近似评分：四维等权）
    dims = [c for c in ("D2_turn", "D3_sector", "D4_position", "D5_character")
            if c in p.columns]
    if dims:
        s = None
        for d in dims:
            t = pl.col(d).fill_null(0.0)
            s = t if s is None else s + t
        p = p.with_columns(s.alias("_s0"))
        # 面板 D 列是旧方向产物，这里只用它做"极端评分是否仍无效"的排序探针
        p = p.with_columns((pl.col("_s0").rank("average").over("date")
                            / pl.len().over("date")).alias("_s_rank"))
    for f in ("F17", "F22"):
        if f in p.columns:
            p = p.with_columns((pl.col(f).rank("average", descending=True)
                                .over("date") / pl.len().over("date")).alias(f"_{f.lower()}_rank"))

    rows = []
    ok = []
    print(f"{'条件':24s} {'训练':>9s} {'验证':>9s} {'样本外':>9s}  {'三段同号':>8s}")
    print("-" * 72)
    for name, expr in conds:
        if name.startswith("评分前") or name.startswith("评分后"):
            if "_s_rank" not in p.columns:
                continue
        if "F17" in name and "_f17_rank" not in p.columns:
            continue
        if "F22" in name and "_f22_rank" not in p.columns:
            continue
        try:
            q = p.filter(expr)
        except Exception as e:                       # noqa: BLE001
            print(f"{name:24s} 跳过（{e}）")
            continue
        if q.height < 300:
            print(f"{name:24s} 跳过（样本仅 {q.height}）")
            continue
        vals = []
        for seg, y0, y1 in SEGS:
            s2 = q.filter((pl.col("date").dt.year() >= y0)
                          & (pl.col("date").dt.year() <= y1))
            m, w, n = net(s2[LAB].to_numpy().astype(float))
            vals.append((seg, m, w, n))
        ms = [v[1] for v in vals]
        same = all(m > 0 for m in ms) or all(m < 0 for m in ms)
        flag = "正" if all(m > 0 for m in ms) else ("负" if all(m < 0 for m in ms) else "—")
        print(f"{name:24s} {ms[0]:+9.3f} {ms[1]:+9.3f} {ms[2]:+9.3f}  {flag:>8s}")
        for seg, m, w, n in vals:
            rows.append({"条件": name, "区间": seg, "net均值%": None if m != m else round(m, 3),
                         "胜率%": None if w != w else round(w, 1), "样本": n})
        if all(m > 0 for m in ms):
            ok.append(name)

    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(OUT)
    print(f"\n写入 {OUT}")
    if ok:
        print(f"三段全为正的条件：{ok}")
    else:
        print("结论：没有任何单条件在三个样本段上同时为正。")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
