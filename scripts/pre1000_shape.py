"""5 分钟线核心用途：弱开票的「10:00 前分时形态」能否区分承接与出货。

为什么只做这一件事
------------------
日线证据（`reports/20261203_1010_复核报告.md`）已判定打板族群在 T+1 下不可
交易：反向后唯一有效的信号「首板+竞价弱开」毛 +0.38%，但收益全落在买入当日
日内（+2.08%），隔夜跳空回吐 −1.53%，合法最早出场 E1 仅 +0.30%（测试集
−0.32%，t=−0.16）。所以这批 5 分钟数据**不是用来验证策略**，而是回答一个
具体问题：

    弱开之后，10:00 前的分时走势能否把「弱开有承接」（当天能拉回）
    与「弱开真出货」（继续跌）分开？

若能分开，就有两种可能用途：
    * 规避型：10:00 前分时走坏的票，在 T+2 开盘直接砍（改善 E1）
    * 择型：分时走坏的票干脆不买（但买入在 T+1 竞价，10:00 才知形态，
      已无法规避，只能作为 T+2 出场的依据）

口径与合规
----------
* 数据：`D:/TSP/data_bs/minute5_by_date/{date}.parquet`（`bs_repartition.py`
  产出），列 `symbol, hm, open, high, low, close, volume, amount`，
  `hm` 是 **bar 结束时刻**（`0935` = 覆盖 09:30–09:35，含集合竞价量）。
* 只用 T+1 日 10:00 之前的信息（`hm <= "1000"`）构造特征，
  出场仍然 ≥ T+2，**不违反 T+1**（AGENTS.md §2.3）。
* 特征全部是「10:00 前」可观测的：
    - `open_chg`   ：首根 bar 相对竞价开盘的涨跌
    - `pre1000_ret`：10:00 相对竞价开盘的涨跌
    - `pre1000_amt`：10:00 前成交额占当日比例
    - `pre1000_hi` ：10:00 前最高相对开盘
    - `pre1000_lo` ：10:00 前最低相对开盘
    - `vwap_dev`   ：10:00 前 VWAP 相对收盘位置
    - `red_bars`   ：10:00 前收阳 bar 占比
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

BY_DATE = r"D:\TSP\data_bs\minute5_by_date"
PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
OUT = r"D:\TSP\打板\logs\pre1000_shape.log"
COST = 0.0025


def log(msg: str) -> None:
    print(msg, flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def stat(r: np.ndarray, label: str = "") -> str:
    r = r[np.isfinite(r)]
    if r.size < 5:
        return f"{label}: n={r.size} 不足"
    sd = r.std(ddof=1)
    return (f"{label:20s} n={r.size:5d} 净{(r.mean() - COST) * 100:+7.3f}% "
            f"σ{sd * 100:5.2f}% t={r.mean() / (sd / np.sqrt(r.size)):+5.2f} "
            f"胜{(r > COST).mean() * 100:5.1f}%")


def features_for(day: pl.DataFrame) -> pl.DataFrame:
    """从单日 5 分钟线提取 10:00 前形态特征（只用 hm <= '1000'）。"""
    pre = day.filter(pl.col("hm") <= "1000").sort(["symbol", "hm"])
    if not pre.height:
        return pl.DataFrame()
    first = (pre.group_by("symbol", maintain_order=True)
             .agg([pl.col("open").first().alias("o1"),
                   pl.col("close").first().alias("c1"),
                   pl.col("amount").first().alias("a1")]))
    agg = pre.group_by("symbol").agg([
        pl.col("close").last().alias("c10"),
        pl.col("high").max().alias("hi10"),
        pl.col("low").min().alias("lo10"),
        pl.col("amount").sum().alias("amt10"),
        pl.col("volume").sum().alias("vol10"),
        (pl.col("close") > pl.col("open")).mean().alias("red_ratio"),
        pl.len().alias("nbar"),
        ((pl.col("high") + pl.col("low") + pl.col("close")) / 3
         * pl.col("volume")).sum().alias("_tpv"),
    ])
    f = first.join(agg, on="symbol", how="inner")
    f = f.with_columns([
        (pl.col("c1") / pl.col("o1") - 1).alias("f_open_chg"),
        (pl.col("c10") / pl.col("o1") - 1).alias("f_pre1000_ret"),
        (pl.col("hi10") / pl.col("o1") - 1).alias("f_pre1000_hi"),
        (pl.col("lo10") / pl.col("o1") - 1).alias("f_pre1000_lo"),
        (pl.col("_tpv") / pl.col("vol10").clip(1) / pl.col("c10") - 1)
        .alias("f_vwap_dev"),
        pl.col("red_ratio").alias("f_red"),
        pl.col("nbar").alias("f_nbar"),
    ]).drop(["o1", "c1", "a1", "c10", "hi10", "lo10", "vol10",
             "_tpv", "red_ratio", "nbar"])
    return f


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()
    if not os.path.isdir(BY_DATE):
        log(f"没有按日期分区：{BY_DATE}（先跑 scripts/bs_repartition.py）")
        return
    avail = sorted(os.path.basename(p)[:-8]
                   for p in os.listdir(BY_DATE) if p.endswith(".parquet"))
    log(f"可用日期分区 {len(avail)} 天：{avail[0]}..{avail[-1]}" if avail else "无")

    # 信号样本：首板 + 竞价弱开（反向后唯一有效方向）
    p = pl.read_parquet(PANEL)
    eps = C.LIMIT_EPS
    p = p.filter(
        pl.col("is_sealed") & pl.col("open_1").is_not_null()
        & pl.col("gap").is_not_null()
        & ~((pl.col("open_1") >= pl.col("limit_px_1") - eps)
            & (pl.col("low_1") >= pl.col("limit_px_1") - eps)))
    p = p.with_columns([
        (pl.col("open_2") * pl.col("f_2")
         / (pl.col("open_1") * pl.col("f_1")) - 1).alias("r_e1"),
        (pl.col("close_2") * pl.col("f_2")
         / (pl.col("open_1") * pl.col("f_1")) - 1).alias("r_e0p"),
        pl.col("gap").rank("average").over("date").alias("_gr"),
        pl.len().over("date").alias("_gn"),
    ]).with_columns((pl.col("_gr") / pl.col("_gn")).alias("gap_q"))
    sig = p.filter((pl.col("consecutive_limit_ups") == 1)
                   & (pl.col("gap_q") <= 0.10) & (pl.col("gap") < 0))
    log(f"信号（首板+弱开）{sig.height} 笔")

    # 特征只需要买入日（T+1）的分时——即信号日的下一交易日
    need = (sig.select([pl.col("symbol"),
                        pl.col("date_1").cast(pl.Utf8).str.slice(0, 10)
                        .alias("buy_date")])
            .unique())
    byday: dict[str, list[pl.DataFrame]] = {}
    for r in need.iter_rows(named=True):
        byday.setdefault(r["buy_date"], []).append(
            pl.DataFrame({"symbol": [r["symbol"]]}))

    rows = []
    hit_days = 0
    for d, syms in sorted(byday.items()):
        f = os.path.join(BY_DATE, f"{d}.parquet")
        if not os.path.exists(f):
            continue
        day = pl.read_parquet(f)
        want = pl.concat(syms)["symbol"].unique().to_list()
        day = day.filter(pl.col("symbol").is_in(want))
        if not day.height:
            continue
        fe = features_for(day)
        if not fe.height:
            continue
        fe = fe.with_columns(pl.lit(d).alias("buy_date"))
        rows.append(fe)
        hit_days += 1
    if not rows:
        log("没有任何一天的 5 分钟数据覆盖到信号样本，无法分析")
        return
    feat = pl.concat(rows, how="diagonal_relaxed")
    log(f"5 分钟特征覆盖 {hit_days} 天 / {feat.height} 笔")

    df = sig.join(feat, on=["symbol", "buy_date"], how="inner")
    log(f"可分析样本 {df.height} 笔（{df['date'].n_unique()} 个信号日）")

    # ---- 特征分桶 vs 两种合法出场 ----
    for fname, lab in (("f_pre1000_ret", "10:00前涨跌"),
                       ("f_open_chg", "首根bar涨跌"),
                       ("f_red", "10:00前阳线占比"),
                       ("f_vwap_dev", "VWAP偏离")):
        if fname not in df.columns:
            continue
        log("\n" + "=" * 74)
        log(f"{lab}（{fname}）五等分 vs 合法出场")
        log("=" * 74)
        x = df[fname].to_numpy().astype(float)
        x = x[np.isfinite(x)]
        if x.size < 50:
            log("  样本不足")
            continue
        cuts = [float(np.percentile(x, q)) for q in (20, 40, 60, 80)]
        b = [-np.inf] + cuts + [np.inf]
        for lo, hi in zip(b, b[1:]):
            s = df.filter((pl.col(fname) >= lo) & (pl.col(fname) < hi))
            if s.height < 10:
                continue
            log(f"  [{lo:+8.4f},{hi:+8.4f}) n={s.height:4d}")
            log("     " + stat(s["r_e1"].to_numpy().astype(float), "E1 T+2开盘卖"))
            log("     " + stat(s["r_e0p"].to_numpy().astype(float), "E0p T+2收盘卖"))

    # ---- 相关性 ----
    log("\n" + "=" * 74)
    log("特征与两种出场的相关性（10:00 前形态 → T+2 收益）")
    log("=" * 74)
    for fname in ("f_open_chg", "f_pre1000_ret", "f_pre1000_hi",
                  "f_pre1000_lo", "f_vwap_dev", "f_red", "amt10"):
        if fname not in df.columns:
            continue
        x = df[fname].to_numpy().astype(float)
        for tgt in ("r_e1", "r_e0p"):
            y = df[tgt].to_numpy().astype(float)
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < 50:
                continue
            r = float(np.corrcoef(x[m], y[m])[0, 1])
            log(f"  {fname:18s} vs {tgt:6s} corr={r:+.4f}  n={int(m.sum())}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
