"""侦察：趋势 / 超跌反弹 两条路线在全量日线上是否有信号。

口径（沿用仓库既有教训）：
- 信号在 T 日收盘后确定（只用 <= T 的数据）
- T+1 开盘价买入，这是唯一「看得见又买得到」的价格
- 收益 = T+1 开盘 -> T+k 收盘，以及扣除隔夜跳空后的盘中收益
- 与当日全市场等权收益做差，剔除 beta
"""
import sys
from pathlib import Path

import polars as pl

DATA = Path("D:/TSP/data/kline_daily_enriched")
COLS = ["symbol", "date", "open", "high", "low", "close", "volume",
        "amount", "turnover_rate", "consecutive_limit_ups"]


def load() -> pl.DataFrame:
    days = sorted(p.name.split("=")[1] for p in DATA.iterdir() if p.name.startswith("date="))
    df = pl.concat([pl.read_parquet(DATA / f"date={d}" / "part.parquet", columns=COLS)
                    for d in days])
    return df.filter(~pl.col("symbol").str.ends_with(".BJ"))


def build(df: pl.DataFrame) -> pl.DataFrame:
    d = df.sort(["symbol", "date"])
    d = d.with_columns([
        pl.col("close").shift(1).over("symbol").alias("c1"),
        pl.col("close").shift(5).over("symbol").alias("c5"),
        pl.col("close").shift(20).over("symbol").alias("c20"),
        pl.col("close").shift(60).over("symbol").alias("c60"),
        pl.col("high").rolling_max(60).over("symbol").alias("h60"),
        pl.col("low").rolling_min(60).over("symbol").alias("l60"),
        pl.col("close").rolling_mean(5).over("symbol").alias("ma5"),
        pl.col("close").rolling_mean(10).over("symbol").alias("ma10"),
        pl.col("close").rolling_mean(20).over("symbol").alias("ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("ma60"),
        pl.col("amount").rolling_mean(5).over("symbol").alias("amt5"),
        pl.col("amount").rolling_mean(20).over("symbol").alias("amt20"),
        pl.col("close").pct_change().over("symbol").rolling_std(20).over("symbol").alias("vol20"),
        pl.col("open").shift(-1).over("symbol").alias("n_open"),
        pl.col("close").shift(-1).over("symbol").alias("n_close"),
        pl.col("close").shift(-2).over("symbol").alias("n2_close"),
        pl.col("open").shift(-2).over("symbol").alias("n2_open"),
        pl.col("close").shift(-5).over("symbol").alias("n5_close"),
    ])
    d = d.with_columns([
        (pl.col("close") / pl.col("h60") - 1).alias("dd60"),      # 距 60 日高点
        (pl.col("close") / pl.col("c5") - 1).alias("mom5"),
        (pl.col("close") / pl.col("c20") - 1).alias("mom20"),
        (pl.col("close") - pl.col("ma20")).alias("bias20"),
        pl.col("vol20").alias("vol20r"),
    ])
    # 均线多头排列强度：close>ma5>ma10>ma20>ma60
    d = d.with_columns(
        ((pl.col("close") > pl.col("ma5")).cast(pl.Int8)
         + (pl.col("ma5") > pl.col("ma10")).cast(pl.Int8)
         + (pl.col("ma10") > pl.col("ma20")).cast(pl.Int8)
         + (pl.col("ma20") > pl.col("ma60")).cast(pl.Int8)
         + (pl.col("close") > pl.col("ma60")).cast(pl.Int8)).alias("ma_score")
    )
    # 未来收益（T+1 开盘买入）
    d = d.with_columns([
        (pl.col("n_close") / pl.col("n_open") - 1).mul(100).alias("intraday"),      # T+1 盘中
        (pl.col("n2_close") / pl.col("n_open") - 1).mul(100).alias("h2"),           # 持 2 日
        (pl.col("n5_close") / pl.col("n_open") - 1).mul(100).alias("h5"),           # 持 5 日
        (pl.col("n_open") / pl.col("close") - 1).mul(100).alias("gap"),             # 隔夜跳空
    ])
    return d


def rank_ic(d: pl.DataFrame, col: str, ret: str, min_n: int = 100) -> tuple:
    rows = d.drop_nulls([col, ret]).filter(pl.col("amount") > 1e7)
    rhos = []
    for _, g in rows.group_by("date"):
        if g.height < min_n:
            continue
        a = g[col].rank().to_numpy()
        b = g[ret].rank().to_numpy()
        n = len(a)
        ma, mb = a.mean(), b.mean()
        num = ((a - ma) * (b - mb)).sum()
        da = ((a - ma) ** 2).sum() ** 0.5
        db = ((b - mb) ** 2).sum() ** 0.5
        if da > 0 and db > 0:
            rhos.append(num / (da * db))
    if not rhos:
        return 0.0, 0.0, 0
    m = sum(rhos) / len(rhos)
    pos = sum(1 for x in rhos if x > 0) / len(rhos)
    return m, pos, len(rhos)


def group_stats(d: pl.DataFrame, mask, name: str, ret: str = "intraday") -> dict:
    g = d.filter(mask).drop_nulls([ret])
    if g.height == 0:
        print(f"  {name:<28} 无样本")
        return {}
    # 基准：当日全市场同口径等权（剔除 beta）
    bm = d.drop_nulls([ret]).group_by("date").agg(pl.col(ret).mean().alias("bm"))
    g = g.join(bm, on="date", how="left")
    ex = (g[ret] - g["bm"]).mean()
    print(f"  {name:<28} n={g.height:<7} 天={g['date'].n_unique():<5} "
          f"绝对{g[ret].mean():+6.2f}%  超额{ex:+6.2f}%  胜率{(g[ret] > 0).mean() * 100:5.1f}%  "
          f"跳空{g['gap'].mean():+5.2f}%")
    return {"n": g.height, "abs": g[ret].mean(), "ex": ex}


def main() -> int:
    print("载入全量日线...", flush=True)
    df = load()
    print(f"{df.height} 行 / {df['symbol'].n_unique()} 标的 / {df['date'].n_unique()} 天")
    d = build(df)
    # 可交易域：主板+创业板，成交额 >= 2000 万，非 ST（用价格粗筛不了，跳过）
    d = d.filter((pl.col("amount") >= 2e7) & pl.col("n_open").is_not_null())
    print(f"可交易域 {d.height} 行")

    print("\n=== 单因子 IC（T+1 盘中收益，非隔夜）===")
    for col in ["ma_score", "mom5", "mom20", "dd60", "bias20", "turnover_rate",
                "vol20r", "amt5", "consecutive_limit_ups"]:
        m, pos, n = rank_ic(d, col, "intraday")
        print(f"  {col:<22} IC={m:+.4f}  正天占比={pos * 100:5.1f}%  天数={n}")

    print("\n=== 路线A 趋势（MA 多头排列 + 强动量）===")
    for k in [3, 4, 5]:
        group_stats(d, pl.col("ma_score") >= k, f"ma_score>={k}")
    group_stats(d, (pl.col("ma_score") >= 5) & (pl.col("mom20") > 0.1), "多头+20日涨>10%")
    group_stats(d, (pl.col("ma_score") >= 5) & (pl.col("dd60") > -0.03), "多头+距60日高<3%")
    group_stats(d, (pl.col("ma_score") >= 5) & (pl.col("turnover_rate") < 5), "多头+换手<5")
    group_stats(d, pl.col("dd60") > -0.03, "仅距60日高<3%")

    print("\n=== 路线B 超跌反弹 ===")
    for x in [0.15, 0.20, 0.30, 0.40]:
        group_stats(d, pl.col("dd60") < -x, f"距60日高<-{x:.0%}")
    group_stats(d, (pl.col("dd60") < -0.30) & (pl.col("vol20r") > 0.05), "超跌+高波动")
    group_stats(d, (pl.col("dd60") < -0.30) & (pl.col("turnover_rate") < 3), "超跌+低换手")
    group_stats(d, (pl.col("dd60") < -0.30) & (pl.col("mom5") < -0.10), "超跌+5日再跌10%")
    group_stats(d, (pl.col("dd60") < -0.30) & (pl.col("close") > pl.col("c1")), "超跌+当日收阳")

    print("\n=== 对照：全市场基准 ===")
    group_stats(d, pl.lit(True), "全体可交易股")

    print("\n=== 持有期对比（超跌 vs 趋势）===")
    for ret, lab in [("intraday", "T+1盘中"), ("h2", "持2日"), ("h5", "持5日")]:
        print(f"  持有期 {lab}")
        group_stats(d, pl.col("dd60") < -0.30, "  超跌<-30%", ret)
        group_stats(d, pl.col("ma_score") >= 5, "  多头排列", ret)
    return 0


if __name__ == "__main__":
    sys.exit(main())
