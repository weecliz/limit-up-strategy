"""诚实检验：10:00 分时形态若用于「T+1 上午 10:00 买入」，还赚钱吗？

为什么要重算
------------
`pre1000_shape2.py` 显示 `f_pre1000_ret` 与 T+2 收益秩相关 +0.68。但那个
收益是从 **T+1 开盘** 算起的，而 10:00 才知道形态 —— 形态强的那批票在
10:00 时已经涨上去了，按 10:00 的价格买入，早盘那段涨幅就拿不到了。

本脚本把买入价改成 T+1 10:00 的收盘价：
    P10(原始价) = open_1 * (1 + f_pre1000_ret)
    买入价的复权等价 = P10 * f_1
    r = open_2*f_2 / (P10*f_1) - 1        （E1，T+2 开盘卖）
    r = close_2*f_2 / (P10*f_1) - 1       （E0p，T+2 收盘卖）

T+1 合规：T+1 10:00 买入，T+2 卖出，隔夜持有。
买不到的情形：10:00 时已在涨停价（P10 >= limit_px_1 - eps）→ 剔除。

对照：同一批票「T+1 开盘买入」的 E1/E0p（`pre1000_shape2.py` 口径）。
差额即 10:00 之前那段涨幅的代价。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
PRE = r"D:\TSP\data_bs\pre1000.csv"
OUT = r"D:\TSP\打板\logs\pre1000_buy1000.log"

COST = 0.0035
EPS = 0.001


def log(msg: str = "") -> None:
    print(msg, flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def one(x: np.ndarray) -> str:
    x = x[np.isfinite(x)]
    if x.size < 10:
        return "样本不足"
    sd = x.std(ddof=1)
    t = x.mean() / (sd / np.sqrt(x.size)) if sd > 0 else 0.0
    return (f"净{(x.mean() - COST) * 100:+7.3f}% 毛{x.mean() * 100:+7.3f}% "
            f"t{t:+6.2f} 胜{(x > COST).mean() * 100:5.1f}% n={x.size}")


def build() -> pl.DataFrame:
    p = pl.read_parquet(PANEL)
    p = p.with_columns(
        pl.col("date_1").cast(pl.Utf8).str.slice(0, 10).alias("buy_date"))
    pre = (pl.read_csv(PRE)
           .with_columns(pl.col("date").cast(pl.Utf8).alias("buy_date"))
           .drop("date"))
    j = p.join(pre, on=["symbol", "buy_date"], how="inner")

    j = j.with_columns([
        # 10:00 原始价（用开放价 × 10:00 相对开盘涨幅）
        (pl.col("open_1") * (1 + pl.col("f_pre1000_ret"))).alias("px1000"),
        # 开盘买入（对照）
        (pl.col("open_2") * pl.col("f_2")
         / (pl.col("open_1") * pl.col("f_1")) - 1).alias("r_open_e1"),
        (pl.col("close_2") * pl.col("f_2")
         / (pl.col("open_1") * pl.col("f_1")) - 1).alias("r_open_e0p"),
    ]).with_columns([
        # 10:00 买入
        (pl.col("open_2") * pl.col("f_2")
         / (pl.col("px1000") * pl.col("f_1")) - 1).alias("r_1000_e1"),
        (pl.col("close_2") * pl.col("f_2")
         / (pl.col("px1000") * pl.col("f_1")) - 1).alias("r_1000_e0p"),
        # 10:00 那格的代价 = 10:00 价 / 开盘价 - 1
        (pl.col("px1000") / pl.col("open_1") - 1).alias("pre_move"),
        # 能不能买：10:00 不在涨停价
        ((pl.col("px1000") < pl.col("limit_px_1") - EPS)
         & (pl.col("open_1") > 0)).alias("can_buy_1000"),
    ])
    return j


def report(df: pl.DataFrame, name: str) -> None:
    n0 = df.height
    d = df.filter(pl.col("can_buy_1000"))
    log(f"\n{name}：{n0} 笔 → 10:00 可买 {d.height} 笔"
        f"（剔除 {n0 - d.height}，10:00 已涨停）")
    if d.height < 10:
        return
    log("  开盘买入（T+1 竞价，对照）")
    log("    E1  " + one(d["r_open_e1"].to_numpy().astype(float)))
    log("    E0p " + one(d["r_open_e0p"].to_numpy().astype(float)))
    log("  10:00 买入（T+1 10:00）")
    log("    E1  " + one(d["r_1000_e1"].to_numpy().astype(float)))
    log("    E0p " + one(d["r_1000_e0p"].to_numpy().astype(float)))

    # 按 10:00 前涨幅分档（10:00 可观测），看「追上午的强势」是否划算
    if d.height >= 100:
        x = d["f_pre1000_ret"].to_numpy().astype(float)
        cuts = [float(np.percentile(x, q)) for q in (20, 40, 60, 80)]
        b = [-np.inf] + cuts + [np.inf]
        log(f"  按 10:00 前涨幅分档（切点 "
            + " ".join(f"{c:+.4f}" for c in cuts) + "）")
        for i, (lo, hi) in enumerate(zip(b, b[1:]), 1):
            s = d.filter((pl.col("f_pre1000_ret") >= lo)
                         & (pl.col("f_pre1000_ret") < hi))
            log(f"    Q{i} n={s.height:4d} | 10:00买E1 "
                + one(s["r_1000_e1"].to_numpy().astype(float)))
            log(f"                  | 10:00买E0p "
                + one(s["r_1000_e0p"].to_numpy().astype(float)))

    # 每日取 10:00 前涨幅最高的 20%（等权），逐日累加
    if d.height >= 200:
        d2 = d.with_columns(
            (pl.col("f_pre1000_ret").rank("ordinal", descending=True)
             .over("buy_date") / pl.len().over("buy_date")).alias("_rk"))
        for top in (0.1, 0.2):
            pick = d2.filter(pl.col("_rk") <= top)
            if pick.height < 50:
                continue
            daily = (pick.group_by("buy_date")
                     .agg([pl.col("r_1000_e1").mean().alias("e1"),
                           pl.col("r_1000_e0p").mean().alias("e0p")])
                     .sort("buy_date"))
            log(f"  每日取前 {top:.0%}（{pick.height} 笔 / "
                f"{daily.height} 天，逐日等权）")
            for col, lab in (("e1", "E1"), ("e0p", "E0p")):
                x = daily[col].to_numpy().astype(float)
                x = x[np.isfinite(x)]
                if x.size < 20:
                    continue
                log(f"    {lab:4s} 日均净{(x.mean() - COST) * 100:+6.3f}% "
                    f"t{x.mean() / (x.std(ddof=1) / np.sqrt(x.size)):+5.2f} "
                    f"胜率{(x > COST).mean() * 100:5.1f}%")


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()
    j = build()
    log(f"面板 ∩ 5 分钟：{j.height} 笔 / {j['symbol'].n_unique()} 只 / "
        f"{j['buy_date'].n_unique()} 日（{j['buy_date'].min()}.."
        f"{j['buy_date'].max()}）")

    sealed = j.filter(pl.col("is_sealed"))
    tradable = sealed.filter(
        ~((pl.col("open_1") >= pl.col("limit_px_1") - EPS)
          & (pl.col("low_1") >= pl.col("limit_px_1") - EPS)))

    log("\n" + "=" * 80)
    log("【一】全封板（剔除一字）")
    log("=" * 80)
    report(tradable, "全封板")

    log("\n" + "=" * 80)
    log("【二】首板 + 竞价弱开（gap<0）")
    log("=" * 80)
    weak = tradable.filter((pl.col("consecutive_limit_ups") == 1)
                           & (pl.col("gap") < 0))
    report(weak, "首板弱开")

    log("\n" + "=" * 80)
    log("【三】首板 + 池内 gap 最低 20%")
    log("=" * 80)
    t3 = tradable.with_columns(
        (pl.col("gap").rank("average").over("date")
         / pl.len().over("date")).alias("gq"))
    deep = t3.filter((pl.col("consecutive_limit_ups") == 1)
                     & (pl.col("gq") <= 0.20))
    report(deep, "首板深弱开")

    # 核心诊断：早盘涨幅已经吃掉了多少可赚的部分
    log("\n" + "=" * 80)
    log("【四】诊断：10:00 前涨幅本身与 T+2 收益的关系（全封板）")
    log("=" * 80)
    d = tradable.filter(pl.col("can_buy_1000"))
    log("  早盘涨幅(pre_move)均值 "
        f"{d['pre_move'].mean() * 100:+.3f}% 中位 "
        f"{d['pre_move'].median() * 100:+.3f}%")
    log("  若在 10:00 买入，可赚的只剩 pre_move 之后的部分：")
    log("    E1  开盘买 %.3f%% → 10:00 买 %.3f%%（差 %.3f pp）"
        % (d["r_open_e1"].mean() * 100, d["r_1000_e1"].mean() * 100,
           (d["r_1000_e1"].mean() - d["r_open_e1"].mean()) * 100))
    log("    E0p 开盘买 %.3f%% → 10:00 买 %.3f%%（差 %.3f pp）"
        % (d["r_open_e0p"].mean() * 100, d["r_1000_e0p"].mean() * 100,
           (d["r_1000_e0p"].mean() - d["r_open_e0p"].mean()) * 100))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
