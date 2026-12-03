"""T+1 合规的出场规则扫描。

为什么重写
----------
`scripts/exit_scan.py` 的 `simulate()` 用 `close_1 / open_1 - 1` 作为收益——
那是「T+1 开盘买、T+1 收盘卖」，**买在当日、卖在当日，违反 A 股 T+1**
（`AGENTS.md` §2.3 已列为硬规则）。它报出的「低 gap 止盈 5% net +0.454%」
等正数全部作废。

本脚本把出场限制在**买入日之后**：
    买入：T+1 开盘（集合竞价出清价 open_1）
    最早可卖：T+2（open_2 或 close_2）

可实现的出场规则
----------------
1. 纯时间出场：T+2 开盘卖 / T+2 收盘卖 / T+3 收盘卖
2. 隔夜止盈止损：用 T+2 的 open_2 判断（开盘即触发就按 open_2 成交），
   日内触发则用 T+2 的 high_2/low_2 —— 但日线没有 high_2/low_2
   （labels 只到 close_2），故只能用 open_2 做隔夜档判断。
3. 分批：T+2 开盘卖一半、T+2 收盘卖一半

**不能做的**：T+2 日内止盈止损（缺 high_2/low_2）。要做得等分钟线抓完。

产物：`logs/exit_scan_t1.log`
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import config as C  # noqa: E402
from limitup import data_loader as dl  # noqa: E402
from limitup import labels as lb  # noqa: E402

OUT = r"D:\TSP\打板\logs\exit_scan_t1.log"
PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
COST = 0.0025      # 买入价=竞价出清价，无买入滑点


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def stat(r: np.ndarray, label: str = "") -> str:
    r = r[np.isfinite(r)]
    if r.size < 5:
        return f"{label}: n={r.size} 不足"
    net = r - COST
    return (f"{label:22s} n={r.size:6d} 毛{r.mean() * 100:+7.3f}% "
            f"净{net.mean() * 100:+7.3f}% 中位{np.median(net) * 100:+7.3f}% "
            f"胜{(net > 0).mean() * 100:5.1f}% "
            f"5%分位{np.percentile(net, 5) * 100:+7.2f}%")


def load() -> pl.DataFrame:
    """封板且 T+1 能买到（非一字封死）的样本，含 T+2/T+3 价格。"""
    p = pl.read_parquet(PANEL)
    eps = C.PRICE_EPS
    p = p.filter(
        pl.col("is_sealed") & pl.col("open_1").is_not_null()
        & pl.col("gap").is_not_null()
        # T+1 一字封死买不到，剔除
        & ~((pl.col("open_1") >= pl.col("limit_px_1") - eps)
            & (pl.col("low_1") >= pl.col("limit_px_1") - eps)))
    # T+3 收盘（_c3/_f3 若面板里没有就从完整日线取）
    if "_c3" not in p.columns:
        d = lb.add_forward_fields(dl.load_daily(None)).sort(["symbol", "date"])
        n3 = (d.with_columns([
            pl.col("raw_close").shift(-3).over("symbol").alias("_c3"),
            pl.col("f").shift(-3).over("symbol").alias("_f3")])
            .select(["symbol", "date", "_c3", "_f3"]))
        p = p.join(n3, on=["symbol", "date"], how="left")
    p = p.with_columns(
        (pl.col("gap").rank("average").over("date")
         / pl.len().over("date")).alias("_gp"))
    return p.filter(pl.col("open_1") > 0)


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()
    p = load()
    log(f"封板且 T+1 可买 {p.height} 条 / {p['date'].n_unique()} 天")
    log(f"成本口径 {COST * 100:.2f}%（买入价=集合竞价出清价，不含买入滑点）")

    o1 = pl.col("open_1") * pl.col("f_1")
    segs = [("全池", p),
            ("gap Q20-90（v6.6 带）",
             p.filter((pl.col("_gp") >= 0.20) & (pl.col("_gp") <= 0.90))),
            ("低 gap Q0-30", p.filter(pl.col("_gp") <= 0.30)),
            ("首板 & 低gap Q0-30",
             p.filter((pl.col("consecutive_limit_ups") == 1)
                      & (pl.col("_gp") <= 0.30)))]

    for sname, seg in segs:
        if seg.height < 100:
            continue
        log("\n" + "=" * 100)
        log(f"=== {sname}（{seg.height} 条）===")
        log("=" * 100)

        # ---- 1. 纯时间出场（全部 T+1 合规）----
        log("  -- 纯时间出场（全部合规：卖出日 > 买入日）--")
        for nm, expr in (
            ("T+2 开盘卖（最早合法）",
             pl.col("open_2") * pl.col("f_2") / o1 - 1),
            ("T+2 收盘卖", pl.col("close_2") * pl.col("f_2") / o1 - 1),
            ("T+3 收盘卖", pl.col("_c3") * pl.col("_f3") / o1 - 1),
            ("T+2开+T+2收 各半",
             ((pl.col("open_2") + pl.col("close_2")) / 2 * pl.col("f_2") / o1 - 1)),
        ):
            r = seg.select(expr.alias("r"))["r"].to_numpy().astype(float)
            log("  " + stat(r, nm))

        # ---- 2. 隔夜止盈（用 open_2 判断，T+2 开盘即卖）----
        log("\n  -- 隔夜止盈（T+2 开盘价触发；T+1 买入后持有的第一晚）--")
        base = (pl.col("close_2") * pl.col("f_2") / o1 - 1)
        g2 = (pl.col("open_2") * pl.col("f_2") / o1 - 1)
        for tp in (0.03, 0.05, 0.07, 0.09, 0.15):
            r = (pl.when(g2 >= tp).then(tp).otherwise(base)
                 .alias("r"))
            a = seg.select(r)["r"].to_numpy().astype(float)
            log("  " + stat(a, f"隔夜止盈 {tp:.0%}"))
        _b = seg.select(base.alias("r"))["r"].to_numpy().astype(float)
        log("  " + stat(_b, "不止盈（基准）"))

        # ---- 3. 隔夜止损 ----
        # 关键：T+2 开盘已低于止损线时，成交价是**开盘价**（跳空无法在止损价成交），
        # 不能假设按 -sl 成交——那会系统性高估收益。
        log("\n  -- 隔夜止损（T+2 开盘价触发，按实际开盘价成交）--")
        for sl in (0.03, 0.05, 0.07, 0.09):
            r = (pl.when(g2 <= -sl).then(g2).otherwise(base).alias("r"))
            a = seg.select(r)["r"].to_numpy().astype(float)
            log("  " + stat(a, f"隔夜止损 {sl:.0%}"))

        # ---- 4. 隔夜止盈 + 隔夜止损 ----
        log("\n  -- 隔夜止盈 + 止损组合（止损按开盘价，止盈假设能成交）--")
        best = []
        for tp in (0.03, 0.05, 0.07, 0.09):
            for sl in (0.03, 0.05, 0.07, 0.09):
                r = (pl.when(g2 <= -sl).then(g2)
                     .when(g2 >= tp).then(tp)
                     .otherwise(base).alias("r"))
                a = seg.select(r)["r"].to_numpy().astype(float)
                net = a.mean() - COST
                best.append((net, tp, sl, stat(a, f"TP{tp:.0%}/SL{sl:.0%}")))
        best.sort(reverse=True)
        for _, _, _, line in best[:5]:
            log("  " + line)

    # ---- 5. 分年（T+2 收盘卖 = v6.6 的 E0p 口径）----
    log("\n" + "=" * 100)
    log("=== 分年：T+2 收盘卖（合规基准）===")
    log("=" * 100)
    for sname, seg in segs[:1] + segs[2:3]:
        log(f"\n  【{sname}】")
        for y in sorted(seg["date"].dt.year().unique().to_list()):
            s = seg.filter(pl.col("date").dt.year() == y)
            r = s.select((pl.col("close_2") * pl.col("f_2") / o1 - 1)
                         .alias("r"))["r"].to_numpy().astype(float)
            if r.size < 20:
                continue
            log("  " + stat(r, str(y)))

    log("\n注：T+2 日内止盈止损需 high_2/low_2，日线无此字段；"
        "待 5 分钟线抓完后可做。")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
