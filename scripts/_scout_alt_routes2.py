"""第二轮：超跌反弹 vs 趋势，带环境门控、成本与组合回测。

第一轮结论（scripts/_scout_alt_routes.py）：
- 趋势（均线多头）T+1 盘中超额 +0.03%，5 日为 -0.18% → 无效
- 超跌（距 60 日高 <-40%）T+1 盘中 +0.51%，超额 +0.16% → 微弱但有单调性
本轮回答三件事：
1. 超跌的超额在哪些环境下成立（regime phase 门控）
2. 换一种「超跌」定义能否提升（连续下跌天数、偏离均线、缩量）
3. 扣成本后的组合净值曲线长什么样
"""
import sys
from pathlib import Path

import polars as pl

DATA = Path("D:/TSP/data/kline_daily_enriched")
REGIME = Path("D:/TSP/data/regime_history/part.parquet")
COLS = ["symbol", "date", "open", "high", "low", "close", "volume",
        "amount", "turnover_rate", "consecutive_limit_ups"]
COST = 0.12  # 双边成本，百分点


def load() -> pl.DataFrame:
    days = sorted(p.name.split("=")[1] for p in DATA.iterdir() if p.name.startswith("date="))
    df = pl.concat([pl.read_parquet(DATA / f"date={d}" / "part.parquet", columns=COLS)
                    for d in days])
    return df.filter(~pl.col("symbol").str.ends_with(".BJ"))


def build(df: pl.DataFrame) -> pl.DataFrame:
    d = df.sort(["symbol", "date"]).with_columns([
        pl.col("close").shift(1).over("symbol").alias("c1"),
        pl.col("close").shift(5).over("symbol").alias("c5"),
        pl.col("close").shift(20).over("symbol").alias("c20"),
        pl.col("high").rolling_max(60).over("symbol").alias("h60"),
        pl.col("close").rolling_max(20).over("symbol").alias("cl20"),
        pl.col("close").rolling_mean(5).over("symbol").alias("ma5"),
        pl.col("close").rolling_mean(10).over("symbol").alias("ma10"),
        pl.col("close").rolling_mean(20).over("symbol").alias("ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("ma60"),
        pl.col("amount").rolling_mean(20).over("symbol").alias("amt20"),
        pl.col("close").pct_change().over("symbol").rolling_std(20).over("symbol").alias("vol20"),
        pl.col("open").shift(-1).over("symbol").alias("n_open"),
        pl.col("close").shift(-1).over("symbol").alias("n_close"),
        pl.col("open").shift(-2).over("symbol").alias("n2_open"),
        pl.col("close").shift(-2).over("symbol").alias("n2_close"),
        pl.col("open").shift(-3).over("symbol").alias("n3_open"),
        pl.col("close").shift(-3).over("symbol").alias("n3_close"),
        pl.col("close").shift(-5).over("symbol").alias("n5_close"),
    ])
    # 连续下跌天数：当日 close < 前一日 close 的连续计数
    d = d.with_columns((pl.col("close") < pl.col("c1")).alias("dn"))
    d = d.with_columns(
        pl.when(pl.col("dn")).then(1).otherwise(0).cum_sum().over(["symbol", (pl.col("dn") != pl.col("dn").shift(1).over("symbol")).cum_sum()]).alias("_run")
    )
    d = d.with_columns(pl.when(pl.col("dn")).then(pl.col("_run")).otherwise(0).alias("down_days")).drop("_run", "dn")
    d = d.with_columns([
        (pl.col("close") / pl.col("h60") - 1).alias("dd60"),
        (pl.col("close") / pl.col("cl20") - 1).alias("dd20"),
        (pl.col("close") / pl.col("ma20") - 1).alias("bias20"),
        (pl.col("close") / pl.col("ma60") - 1).alias("bias60"),
        (pl.col("close") / pl.col("c5") - 1).alias("mom5"),
        (pl.col("close") / pl.col("c20") - 1).alias("mom20"),
        (pl.col("amt20") / pl.col("amount")).alias("vol_shrink"),
        ((pl.col("high") - pl.col("low")) / pl.col("c1")).alias("amp"),
    ])
    d = d.with_columns([
        (pl.col("n_close") / pl.col("n_open") - 1).mul(100).alias("r1"),
        (pl.col("n2_close") / pl.col("n_open") - 1).mul(100).alias("r2"),
        (pl.col("n3_close") / pl.col("n_open") - 1).mul(100).alias("r3"),
        (pl.col("n5_close") / pl.col("n_open") - 1).mul(100).alias("r5"),
        (pl.col("n_open") / pl.col("close") - 1).mul(100).alias("gap"),
    ])
    # 买不到：次日一字涨停开盘（开盘即涨停价且开盘=最高=最低）
    d = d.with_columns(
        ((pl.col("n_open") / pl.col("close") - 1) >= 0.095).alias("untradable")
    )
    return d


def join_regime(d: pl.DataFrame) -> pl.DataFrame:
    r = pl.read_parquet(REGIME).select(
        ["date", "phase", "score", "limit_up", "seal_rate", "up_ratio", "max_consecutive"]
    ).with_columns(pl.col("date").cast(pl.String).str.to_date())
    return d.join(r, on="date", how="left")


def st(df: pl.DataFrame) -> pl.DataFrame:
    ins = pl.read_parquet(Path("D:/TSP/data/instruments/instruments.parquet"))
    names = ins.select("symbol", "name")
    return df.join(names, on="symbol", how="left")

def show(g: pl.DataFrame, name: str, ret: str = "r1") -> dict:
    g = g.drop_nulls([ret])
    if g.height < 100:
        print(f"  {name:<32} 样本不足 n={g.height}")
        return {}
    print(f"  {name:<32} n={g.height:<7} 天={g['date'].n_unique():<5} "
          f"{ret}{g[ret].mean():+6.2f}%  净{g[ret].mean() - COST:+6.2f}%  "
          f"胜率{(g[ret] > 0).mean() * 100:5.1f}%  中位{g[ret].median():+6.2f}%")
    return {"n": g.height, "mean": g[ret].mean(), "win": (g[ret] > 0).mean()}


def main() -> int:
    print("载入...", flush=True)
    df = load()
    d = build(df)
    d = join_regime(d)
    d = st(d)
    # 可交易域：非 ST、非退市、成交额 >= 2000 万、有次日行情、次日可买
    d = d.filter(
        (pl.col("amount") >= 2e7)
        & pl.col("n_open").is_not_null()
        & pl.col("name").is_not_null()
        & ~pl.col("name").str.contains("ST")
        & ~pl.col("name").str.contains("退")
    )
    print(f"可交易域 {d.height} 行 / {d['symbol'].n_unique()} 标的")

    print("\n=== 1) 基准 ===")
    show(d, "全体可交易", "r1")
    show(d.filter(pl.col("r5").is_not_null()), "全体可交易(5日)", "r5")

    print("\n=== 2) 「超跌」定义的几种写法（T+1 盘中）===")
    defs = [
        ("距60日高 <-30%", pl.col("dd60") < -0.30),
        ("距60日高 <-40%", pl.col("dd60") < -0.40),
        ("距60日高 <-50%", pl.col("dd60") < -0.50),
        ("距20日高 <-20%", pl.col("dd20") < -0.20),
        ("偏离MA20 <-15%", pl.col("bias20") < -0.15),
        ("偏离MA20 <-20%", pl.col("bias20") < -0.20),
        ("20日跌 >25%", pl.col("mom20") < -0.25),
        ("5日跌 >15%", pl.col("mom5") < -0.15),
        ("连跌 >=4 天", pl.col("down_days") >= 4),
        ("连跌 >=6 天", pl.col("down_days") >= 6),
    ]
    for nm, c in defs:
        show(d.filter(c), nm)

    print("\n=== 3) 超跌 + 附加条件（基础 = 距60日高<-40%）===")
    base = pl.col("dd60") < -0.40
    add = [
        ("+缩量(额<20日均50%)", pl.col("vol_shrink") > 2.0),
        ("+放大(额>20日均150%)", pl.col("vol_shrink") < 0.67),
        ("+高波动vol20>5%", pl.col("vol20") > 0.05),
        ("+低换手<3", pl.col("turnover_rate") < 3),
        ("+当日收阳", pl.col("close") > pl.col("c1")),
        ("+当日收阴", pl.col("close") < pl.col("c1")),
        ("+振幅<6%", pl.col("amp") < 0.06),
        ("+市值<=100亿", pl.col("amount") < 1e10),
    ]
    for nm, c in add:
        show(d.filter(base & c), nm)

    print("\n=== 4) 分环境门控（基础 = 距60日高<-40% vs 全体）===")
    for ph in d["phase"].drop_nulls().unique().to_list():
        grp = d.filter(pl.col("phase") == ph)
        show(grp, f"[全体] phase={ph}")
        show(grp.filter(base), f"[超跌<-40%] phase={ph}")

    print("\n=== 5) 市场状态门（当日涨停家数）===")
    for lo, hi, nm in [(0, 40, "涨停<40"), (40, 80, "涨停40-80"), (80, 150, "涨停80-150"), (150, 999, "涨停>150")]:
        grp = d.filter((pl.col("limit_up") >= lo) & (pl.col("limit_up") < hi))
        show(grp.filter(base), f"超跌<-40% {nm}")

    print("\n=== 6) 持有期（超跌<-40% 分环境）===")
    for ph in ["ice", "ebb", "repair", "climax"]:
        grp = d.filter((pl.col("phase") == ph) & base)
        if grp.height < 100:
            continue
        for ret in ["r1", "r2", "r3", "r5"]:
            show(grp, f"phase={ph} 超跌", ret)
    return 0


if __name__ == "__main__":
    sys.exit(main())
