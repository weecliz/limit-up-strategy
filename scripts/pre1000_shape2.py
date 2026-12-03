"""10:00 前分时形态能否区分「弱开有承接」与「弱开真出货」。

数据来源
--------
* 日线面板 `D:/TSP/data_bs/panel_daily_only.parquet`（11.8 万封板样本）
* 5 分钟特征 `D:/TSP/data_bs/pre1000.csv`（服务器 `extract_pre1000.py` 产出，
  只用 hm <= '1000' 的 bar，10:00 前可观测）

口径
----
* `buy_date` = `date_1`（T+1，买入日）。特征取买入日 10:00 前的分时。
* 出场仍 >= T+2，不违反 T+1（AGENTS.md §2.3）：
    E1  = T+2 开盘卖  `open_2*f_2/(open_1*f_1)-1`
    E0p = T+2 收盘卖  `close_2*f_2/(open_1*f_1)-1`
* 成本 0.350%（与 `daily_only_eval.py` 一致）。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
PRE = r"D:\TSP\data_bs\pre1000.csv"
OUT = r"D:\TSP\打板\logs\pre1000_shape2.log"

COST = 0.0035
FEATS = ["f_open_chg", "f_pre1000_ret", "f_pre1000_hi", "f_pre1000_lo",
         "f_vwap_dev", "f_red", "amt10"]


def log(msg: str = "") -> None:
    print(msg, flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def load() -> pl.DataFrame:
    p = pl.read_parquet(PANEL)
    p = p.with_columns(
        pl.col("date_1").cast(pl.Utf8).str.slice(0, 10).alias("buy_date"))
    pre = (pl.read_csv(PRE)
           .with_columns(pl.col("date").cast(pl.Utf8).alias("buy_date"))
           .drop("date"))
    j = p.join(pre, on=["symbol", "buy_date"], how="inner")
    # 首板+弱开 的池内分位（重算，避免依赖面板里的旧 rank）
    j = j.with_columns([
        (pl.col("open_2") * pl.col("f_2")
         / (pl.col("open_1") * pl.col("f_1")) - 1).alias("r_e1"),
        (pl.col("close_2") * pl.col("f_2")
         / (pl.col("open_1") * pl.col("f_1")) - 1).alias("r_e0p"),
        pl.col("gap").rank("average").over("date").alias("_gr"),
        pl.len().over("date").alias("_gn"),
    ]).with_columns((pl.col("_gr") / pl.col("_gn")).alias("gq"))
    return j


def desc(s: pl.DataFrame, label: str) -> str:
    if s.height < 10:
        return f"{label:22s} n={s.height:4d} 样本不足"
    a = s["r_e1"].to_numpy().astype(float)
    b = s["r_e0p"].to_numpy().astype(float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 10 or b.size < 10:
        return f"{label:22s} n={s.height:4d} 有效样本不足"

    def one(x: np.ndarray) -> str:
        sd = x.std(ddof=1)
        t = x.mean() / (sd / np.sqrt(x.size)) if sd > 0 else 0.0
        return (f"净{(x.mean() - COST) * 100:+6.3f}% "
                f"t{t:+5.2f} 胜{(x > COST).mean() * 100:4.1f}%")

    return (f"{label:22s} n={s.height:4d} | E1 {one(a)} | "
            f"E0p {one(b)}")


def quintile_table(df: pl.DataFrame, fname: str, title: str) -> None:
    if fname not in df.columns:
        return
    x = df[fname].to_numpy().astype(float)
    ok = np.isfinite(x)
    x = x[ok]
    if x.size < 100:
        log(f"  {title}: 有效样本 {x.size} 不足 100")
        return
    cuts = [float(np.percentile(x, q)) for q in (20, 40, 60, 80)]
    log(f"\n  {title}（{fname}）五等分")
    log(f"    切点 " + " ".join(f"{c:+.4f}" for c in cuts))
    b = [-np.inf] + cuts + [np.inf]
    for i, (lo, hi) in enumerate(zip(b, b[1:]), 1):
        s = df.filter((pl.col(fname) >= lo) & (pl.col(fname) < hi))
        log("    " + desc(s, f"Q{i} [{lo:+.3f},{hi:+.3f})"))


def ic_table(df: pl.DataFrame) -> None:
    log("\n" + "=" * 78)
    log("秩相关（Spearman）特征 → T+2 收益")
    log("=" * 78)
    for f in FEATS:
        if f not in df.columns:
            continue
        for tgt in ("r_e1", "r_e0p"):
            d = df.select([pl.col(f), pl.col(tgt)]).drop_nulls()
            if d.height < 100:
                continue
            x = d[f].rank("average").to_numpy().astype(float)
            y = d[tgt].rank("average").to_numpy().astype(float)
            r = float(np.corrcoef(x, y)[0, 1])
            t = r * np.sqrt((d.height - 2) / max(1e-12, 1 - r * r))
            log(f"  {f:16s} vs {tgt:6s} rho={r:+.4f} t={t:+5.2f} n={d.height}")


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()
    j = load()
    log(f"面板 ∩ 5 分钟特征：{j.height} 笔 / {j['symbol'].n_unique()} 只 / "
        f"{j['buy_date'].n_unique()} 个买入日")
    log(f"区间 {j['buy_date'].min()} .. {j['buy_date'].max()}")

    sealed = j.filter(pl.col("is_sealed"))
    log(f"其中封板样本 {sealed.height} 笔")

    # 排除无法定价的一字（开盘即涨停且全天不破）
    eps = 0.001
    tradable = sealed.filter(
        ~((pl.col("open_1") >= pl.col("limit_px_1") - eps)
          & (pl.col("low_1") >= pl.col("limit_px_1") - eps)))
    log(f"剔除一字后 {tradable.height} 笔")

    # ---- 1. 全封板样本 ----
    log("\n" + "=" * 78)
    log("【一】全封板样本：分时形态 → 合法出场")
    log("=" * 78)
    log("  " + desc(tradable, "全部"))
    for f in FEATS:
        quintile_table(tradable, f, "全封板")

    # ---- 2. 首板 + 弱开（反向后唯一有效方向）----
    weak = tradable.filter((pl.col("consecutive_limit_ups") == 1)
                           & (pl.col("gap") < 0))
    log("\n" + "=" * 78)
    log(f"【二】首板 + 竞价弱开（gap<0）：{weak.height} 笔")
    log("=" * 78)
    log("  " + desc(weak, "全部弱开"))
    for f in FEATS:
        quintile_table(weak, f, "首板弱开")

    # ---- 3. 更严：弱开且池内 gap 最低 20% ----
    deep = weak.filter(pl.col("gq") <= 0.20)
    log("\n" + "=" * 78)
    log(f"【三】首板 + 弱开 + 池内 gap 最低 20%：{deep.height} 笔")
    log("=" * 78)
    log("  " + desc(deep, "全部"))
    for f in FEATS[:5]:
        quintile_table(deep, f, "深弱开")

    # ---- 4. IC ----
    log("\n" + "=" * 78)
    log("【四】全封板样本 IC")
    log("=" * 78)
    ic_table(tradable)
    log("\n【五】首板弱开样本 IC")
    ic_table(weak)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
