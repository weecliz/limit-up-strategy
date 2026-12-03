# -*- coding: utf-8 -*-
"""每日评分追踪：收盘后跑评分 → 次日记录实际表现 → 累积样本外数据。

设计目标
--------
只用 10 天数据无法确定「封板时间」「炸板次数」的真实权重。
本脚本每天收盘后自动运行，把「当日评分」和「次日实际表现」配对存盘，
积累 30~50 个交易日后可做有效验证，无需额外数据成本。

数据流
------
  Day T  收盘后：跑 v4 评分，写入 track/scores_T.csv（含评分，尚无结果）
  Day T+1 收盘后：取 T 日评分池的次日表现，回填 track/results_T.csv
                  （即用 T+1 的收盘价对比 T 日收盘）

累积产物
--------
  track/scores/YYYYMMDD.csv    当日评分快照
  track/results/YYYYMMDD.csv   T 日评分池的次日表现
  track/pool.parquet           全部已配对样本（用于统计）
  reports/YYYYMMDD_追踪报告.md  当日简报

用法
----
  python -I scripts/track_daily.py              # 自动判断：收盘后跑评分 + 回填昨日
  python -I scripts/track_daily.py --date 2026-12-01
  python -I scripts/track_daily.py --stats      # 只看累计统计
"""
import argparse
import os
import sys

import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csv_zh import write_csv_zh

DATA = "D:/TSP/data"
ROOT = "D:/TSP/打板"
TRACK = f"{ROOT}/track"
SCORE_DIR = f"{TRACK}/scores"
RESULT_DIR = f"{TRACK}/results"
POOL = f"{TRACK}/pool.parquet"


def trading_days():
    d = sorted(x.split("=")[1] for x in os.listdir(f"{DATA}/kline_daily_enriched")
               if x.startswith("date="))
    return d


def ensure_dirs():
    for p in (SCORE_DIR, RESULT_DIR):
        os.makedirs(p, exist_ok=True)


def run_score(date):
    """调用主评分脚本，产出 reports/YYYYMMDD_limitup_scored.csv，再归档到 track/scores。"""
    import subprocess
    r = subprocess.run(
        [sys.executable, f"{ROOT}/scripts/limitup_strength.py", date],
        capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if r.returncode != 0:
        print(f"[错误] 评分脚本失败:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
        return None
    src = f"{ROOT}/reports/{date.replace('-', '')}_limitup_scored.csv"
    if not os.path.exists(src):
        print(f"[错误] 未找到产出 {src}")
        return None
    dst = f"{SCORE_DIR}/{date.replace('-', '')}.csv"
    pl.read_csv(src).write_csv(dst)
    print(f"[评分] {date} → {dst} ({pl.read_csv(dst).height} 只)")
    return dst


def backfill(date):
    """回填 date 日评分池的「次日表现」。需要 date 的下一交易日已有日线数据。"""
    days = trading_days()
    if date not in days:
        print(f"[跳过] {date} 不是交易日")
        return None
    i = days.index(date)
    if i + 1 >= len(days):
        print(f"[跳过] {date} 之后无交易日数据")
        return None
    nxt = days[i + 1]

    score_path = f"{SCORE_DIR}/{date.replace('-', '')}.csv"
    if not os.path.exists(score_path):
        print(f"[跳过] 无 {date} 评分快照")
        return None

    sc = pl.read_csv(score_path)
    d_t = pl.read_parquet(f"{DATA}/kline_daily_enriched/date={date}/part.parquet").select(
        ["symbol", pl.col("close").alias("buy_price")])
    d_n = pl.read_parquet(f"{DATA}/kline_daily_enriched/date={nxt}/part.parquet").select(
        ["symbol", pl.col("open").alias("n_open"), pl.col("close").alias("n_close"),
         pl.col("high").alias("n_high"), pl.col("low").alias("n_low"),
         pl.col("consecutive_limit_ups").alias("n_board")])

    # 评分快照已是中文列名，转回英文便于计算
    from csv_zh import COLUMN_ZH
    rev = {}
    for k, v in COLUMN_ZH.items():
        rev.setdefault(v, k)          # 保留第一个（symbol 优先于 code）
    rev["代码"] = "symbol"
    sc = sc.rename({c: rev.get(c, c) for c in sc.columns})

    m = (sc.join(d_t, on="symbol", how="inner")
           .join(d_n, on="symbol", how="inner"))
    if m.height == 0:
        print(f"[跳过] {date} 无有效配对样本")
        return None

    m = m.with_columns([
        (pl.col("n_open") / pl.col("buy_price") - 1).mul(100).alias("r_open"),
        (pl.col("n_close") / pl.col("buy_price") - 1).mul(100).alias("r_close"),
        (pl.col("n_high") / pl.col("buy_price") - 1).mul(100).alias("r_high"),
        (pl.col("n_low") / pl.col("buy_price") - 1).mul(100).alias("r_low"),
        (pl.col("n_board") >= 2).alias("is_lianban"),
        pl.lit(date).alias("d1"),
        pl.lit(nxt).alias("d2"),
    ])
    # 日内排名（消除日间涨跌影响）
    n = m.height
    m = m.with_columns(
        (pl.col("score").rank(descending=True) / n).alias("score_pct"))

    out = f"{RESULT_DIR}/{date.replace('-', '')}.csv"
    keep = ["d1", "d2", "symbol", "name", "score", "score_pct",
            "consecutive_limit_ups", "first_seal", "breaks", "turnover_rate",
            "concept_density", "amount_yi", "tradable", "verdict",
            "buy_price", "n_open", "n_close", "n_high", "n_low",
            "r_open", "r_close", "r_high", "r_low", "is_lianban"]
    m.select([c for c in keep if c in m.columns]).write_csv(out)
    print(f"[回填] {date} → {nxt}  样本 {m.height} 条 → {out}")
    return out


def rebuild_pool():
    """把所有 results/*.csv 合并成 pool.parquet。"""
    files = sorted(f for f in os.listdir(RESULT_DIR) if f.endswith(".csv")) \
        if os.path.isdir(RESULT_DIR) else []
    if not files:
        print("[池] 暂无配对样本")
        return None
    parts = []
    for f in files:
        try:
            parts.append(pl.read_csv(f"{RESULT_DIR}/{f}"))
        except Exception:
            continue
    if not parts:
        return None
    pool = pl.concat(parts, how="diagonal_relaxed")
    # 去重（同一 d1+symbol 只留一条）
    pool = pool.unique(subset=["d1", "symbol"], keep="last").sort("d1")
    pool.write_parquet(POOL)
    print(f"[池] 累计 {pool.height} 条 / {pool['d1'].n_unique()} 个交易日 → {POOL}")
    return pool


def daily_stats(pool):
    """当日与累计统计。"""
    if pool is None or pool.height == 0:
        return
    print("\n" + "=" * 70)
    print("累计统计（评分分组 vs 次日表现）")
    print("=" * 70)
    p = pool.with_columns(
        pl.when(pl.col("score_pct") <= 0.2).then(pl.lit("TOP20%"))
        .when(pl.col("score_pct") >= 0.8).then(pl.lit("BOT20%"))
        .otherwise(pl.lit("MID")).alias("grp"))
    agg = p.group_by("grp").agg([
        pl.len().alias("n"),
        pl.col("r_open").mean().round(2).alias("次日开盘%"),
        pl.col("r_close").mean().round(2).alias("次日收盘%"),
        (pl.col("r_open") > 0).mean().round(3).alias("高开率"),
        pl.col("is_lianban").mean().round(3).alias("连板率"),
    ]).sort("grp", descending=True)
    print(agg.write_csv(None))

    # 逐日秩相关
    import numpy as np
    def sp(x, y):
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        if rx.std() == 0 or ry.std() == 0:
            return np.nan
        return np.corrcoef(rx, ry)[0, 1]
    rs = []
    for dt, g in pool.group_by("d1", maintain_order=True):
        if g.height < 8:
            continue
        rs.append(sp(g["score"].to_numpy(), g["r_open"].to_numpy()))
    rs = np.array([r for r in rs if not np.isnan(r)])
    if len(rs):
        print(f"\n逐日秩相关 rho: 均值={rs.mean():+.3f}  中位={np.median(rs):+.3f}  "
              f"正天数={int((rs>0).sum())}/{len(rs)}")
        need = int((2.8 / max(abs(rs.mean()), 0.01)) ** 2) + 3
        print(f"统计功效: 检出该效应需约 {need} 个交易日，当前 {len(rs)} 天 "
              f"({'充足' if len(rs) >= need else '仍不足'})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None, help="指定日期 YYYY-MM-DD")
    ap.add_argument("--stats", action="store_true", help="只看累计统计")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ensure_dirs()

    if a.stats:
        if os.path.exists(POOL):
            daily_stats(pl.read_parquet(POOL))
        else:
            print("暂无累计样本")
        return

    days = trading_days()
    if a.date:
        date = a.date
        if date in days:
            run_score(date)
        backfill(date)
    else:
        latest = days[-1]
        run_score(latest)
        # 回填前一天（那天评分池的次日表现已可计算）
        if len(days) >= 2:
            backfill(days[-2])

    pool = rebuild_pool()
    daily_stats(pool)


if __name__ == "__main__":
    main()
