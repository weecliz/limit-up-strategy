"""复核既有「低换手低振幅」策略的可执行性。

背景：reports/20261202_超短策略_低换手低振幅.md 的结论是次日开盘 +4.53%。
但 AGENTS.md 与 reports/20261202_超短龙头_否定结果.md 已确立：
涨停股次日收益几乎全在隔夜跳空，而跳空买不到。

本脚本用同一份数据，把该策略的收益拆成：
  隔夜跳空 / 盘中 / 剔除涨停开盘后的可买口径
以回答「+4.53% 里有多少能落地」。
"""
import sys
from pathlib import Path

import polars as pl

DATA = Path("D:/TSP/data/kline_daily_enriched")
COLS = ["symbol", "date", "open", "high", "low", "close", "amount",
        "turnover_rate", "consecutive_limit_ups"]


def load() -> pl.DataFrame:
    days = sorted(p.name.split("=")[1] for p in DATA.iterdir() if p.name.startswith("date="))
    df = pl.concat([pl.read_parquet(DATA / f"date={d}" / "part.parquet", columns=COLS)
                    for d in days])
    return df.filter(~pl.col("symbol").str.ends_with(".BJ"))


def main() -> int:
    df = load()
    d = df.sort(["symbol", "date"]).with_columns([
        pl.col("close").shift(1).over("symbol").alias("c1"),
        pl.col("open").shift(-1).over("symbol").alias("no"),
        pl.col("close").shift(-1).over("symbol").alias("nc"),
    ])
    d = d.with_columns([
        ((pl.col("high") - pl.col("low")) / pl.col("c1")).alias("amp"),
        ((pl.col("no") / pl.col("close") - 1) * 100).alias("gap"),
        ((pl.col("nc") / pl.col("no") - 1) * 100).alias("intra"),
        ((pl.col("nc") / pl.col("close") - 1) * 100).alias("to_close"),
    ]).drop_nulls(["no", "nc", "c1"])

    mb = d.filter(
        (pl.col("symbol").str.starts_with("60") | pl.col("symbol").str.starts_with("00"))
        & (pl.col("consecutive_limit_ups") >= 1))
    # basic_filter amount_min=1e8（引擎默认，见报告 5.1 节）
    mb_bf = mb.filter(pl.col("amount") >= 1e8)
    strat = mb_bf.filter((pl.col("turnover_rate") <= 5) & (pl.col("amp") <= 0.08)
                         & (pl.col("amount") <= 15e8))

    LIMIT_OPEN = 9.5  # 开盘涨幅 >= 9.5% 视为涨停开盘，买不到

    print("=" * 84)
    print("A) 信号层面：该策略的收益拆解")
    print("=" * 84)
    print(f"{'口径':<16}{'n':>8}{'隔夜跳空':>12}{'盘中':>10}{'昨收→今收':>12}{'高开率':>9}")
    for nm, g in [("主板涨停基准", mb_bf), ("低换手低振幅", strat)]:
        print(f"{nm:<16}{g.height:>8}{g['gap'].mean():>+11.2f}%"
              f"{g['intra'].mean():>+9.2f}%{g['to_close'].mean():>+11.2f}%"
              f"{(g['gap'] > 0).mean() * 100:>8.1f}%")

    print("\n" + "=" * 84)
    print("B) 可执行口径：剔除涨停开盘（买不到）后")
    print("=" * 84)
    b_buy = mb_bf.filter(pl.col("gap") < LIMIT_OPEN)
    s_buy = strat.filter(pl.col("gap") < LIMIT_OPEN)
    print(f"{'口径':<16}{'n':>8}{'可买占比':>10}{'盘中':>10}{'胜率':>9}{'vs基准':>10}")
    base_intra = b_buy["intra"].mean()
    for nm, g, tot in [("主板涨停基准", b_buy, mb_bf.height),
                       ("低换手低振幅", s_buy, strat.height)]:
        print(f"{nm:<16}{g.height:>8}{g.height / tot * 100:>9.1f}%"
              f"{g['intra'].mean():>+9.2f}%{(g['intra'] > 0).mean() * 100:>8.1f}%"
              f"{g['intra'].mean() - base_intra:>+9.2f}pp")

    print("\n" + "=" * 84)
    print("C) 原报告口径复现（不剔涨停开盘，含 basic_filter）")
    print("=" * 84)
    print(f"   基准 n={mb_bf.height} 次日开盘{mb_bf['gap'].mean():+.2f}%")
    print(f"   策略 n={strat.height} 次日开盘{strat['gap'].mean():+.2f}%  "
          f"超额{strat['gap'].mean() - mb_bf['gap'].mean():+.2f}pp")
    print(f"   → 超额全部来自隔夜跳空；盘中为 {strat['intra'].mean():+.2f}%")

    print("\n" + "=" * 84)
    print("D) 换手上限的单调性（可买口径，剔除涨停开盘）")
    print("=" * 84)
    print(f"{'换手上限':<10}{'n':>8}{'盘中':>10}{'vs基准':>10}{'连板率':>9}")
    for t in [3, 4, 5, 8, 15, 100]:
        g = mb_bf.filter((pl.col("turnover_rate") <= t) & (pl.col("amp") <= 0.08)
                         & (pl.col("amount") <= 15e8) & (pl.col("gap") < LIMIT_OPEN))
        if g.height < 100:
            continue
        lb = (g["consecutive_limit_ups"] >= 1).mean() * 100
        print(f"≤{t:<9}{g.height:>8}{g['intra'].mean():>+9.2f}%"
              f"{g['intra'].mean() - base_intra:>+9.2f}pp{lb:>8.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
