"""验证 custom_daban_lowturn_lowamp.py：真实日线全量回放。

关键设计：把 1702 天切成「参数搜索区」和「留出区」，避免用同一批数据既调参又验参。

用法：
    python -I scripts/validate_lowturn_lowamp.py              # 全量 + 留出集检验
    python -I scripts/validate_lowturn_lowamp.py --ablation   # 重跑逐条件 ablation
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import polars as pl

DATA = Path("D:/TSP/data/kline_daily_enriched")
STRATEGY = Path(__file__).with_name("custom_daban_lowturn_lowamp.py")
BANNED = ("exec(", "eval(", "import os", "import sys", "import subprocess",
          "__import__", "getattr(")


def load_strategy(path: Path = STRATEGY):
    spec = importlib.util.spec_from_file_location("_ltla", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


COLS = ["symbol", "date", "open", "high", "low", "close",
        "volume", "amount", "turnover_rate", "consecutive_limit_ups"]


def load_all() -> pl.DataFrame:
    parts = sorted(p.name.split("=")[1] for p in DATA.iterdir() if p.name.startswith("date="))
    df = pl.concat([pl.read_parquet(DATA / f"date={d}" / "part.parquet", columns=COLS)
                    for d in parts])
    return df.filter(~pl.col("symbol").str.ends_with(".BJ"))


def attach_next(df: pl.DataFrame, out: pl.DataFrame) -> pl.DataFrame:
    """把命中行接到真正次日（按全市场交易日历，不是简单 +1 天）的行情。"""
    dates = sorted(df["date"].unique().to_list())
    nmap = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}
    nxt = df.select(["symbol", "date",
                     pl.col("open").alias("n_open"),
                     pl.col("close").alias("n_close"),
                     pl.col("consecutive_limit_ups").alias("n_lu")])
    o = out.with_columns(pl.col("date").replace_strict(nmap, default=None).alias("nd")).drop_nulls("nd")
    j = o.join(nxt, left_on=["symbol", "nd"], right_on=["symbol", "date"], how="inner")
    return j.with_columns([
        (pl.col("n_open") / pl.col("close") - 1).mul(100).alias("r_open"),
        (pl.col("n_close") / pl.col("close") - 1).mul(100).alias("r_close"),
        (pl.col("n_lu") >= 2).alias("lianban"),
    ])


def stats(j: pl.DataFrame, name: str) -> dict:
    if j.height == 0:
        print(f"  {name:<34} 无样本")
        return {}
    r = {
        "n": j.height,
        "days": j["date"].n_unique(),
        "open": j["r_open"].mean(),
        "close": j["r_close"].mean(),
        "up": (j["r_open"] > 0).mean() * 100,
        "lb": j["lianban"].mean() * 100,
        "med": j["r_open"].median(),
    }
    print(f"  {name:<34} n={r['n']:<6} 天={r['days']:<5} "
          f"次日开盘{r['open']:+6.2f}%  收盘{r['close']:+6.2f}%  "
          f"高开率{r['up']:5.1f}%  连板率{r['lb']:5.1f}%")
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", action="store_true")
    args = ap.parse_args()

    print("=" * 78)
    print("1) 静态检查")
    src = STRATEGY.read_text(encoding="utf-8")
    bad = [b for b in BANNED if b in src]
    mod = load_strategy()
    print(f"   禁用调用: {bad if bad else '无'}")
    print(f"   META.id = {mod.META['id']}")
    print(f"   order_by = {mod.META['order_by']}  scoring和 = {sum(mod.META['scoring'].values()):.2f}")
    assert not bad, "含被禁用的调用"
    assert abs(sum(mod.META["scoring"].values()) - 1.0) < 1e-9

    print("\n2) 载入全量日线（1702 天）")
    df = load_all()
    print(f"   {df.height} 行 / {df['symbol'].n_unique()} 标的 / "
          f"{df['date'].min()} ~ {df['date'].max()} / {df['date'].n_unique()} 天")

    base_params = {p["id"]: p["default"] for p in mod.META["params"]}

    if args.ablation:
        print("\n3) 逐条件 ablation（基准 = 主板涨停，n≈105k）")
        d = df.sort(["symbol", "date"]).with_columns(
            pl.col("close").shift(1).over("symbol").alias("pc"))
        d = d.with_columns([
            ((pl.col("high") - pl.col("low")) / pl.col("pc")).alias("amp"),
            (pl.col("open") / pl.col("pc") - 1).alias("ochg")])
        mb = d.filter((pl.col("symbol").str.starts_with("60")
                       | pl.col("symbol").str.starts_with("00"))
                      & (pl.col("consecutive_limit_ups") >= 1))
        lut = mod.META["id"] and {p["id"]: p["default"] for p in mod.META["params"]}
        rows = [
            ("基准 主板涨停", pl.lit(True)),
            ("换手≤5", pl.col("turnover_rate") <= 5),
            ("换手≤4", pl.col("turnover_rate") <= 4),
            ("换手≤3", pl.col("turnover_rate") <= 3),
            ("振幅≤10%", pl.col("amp") <= 0.10),
            ("振幅≤8%", pl.col("amp") <= 0.08),
            ("换手≤5 & 振幅≤8%", (pl.col("turnover_rate") <= 5) & (pl.col("amp") <= 0.08)),
            ("+ 开盘不低开", (pl.col("turnover_rate") <= 5) & (pl.col("amp") <= 0.08) & (pl.col("ochg") >= 0)),
            ("+ 成交额≤15亿(本策略)", (pl.col("turnover_rate") <= 5) & (pl.col("amp") <= 0.08) & (pl.col("amount") <= 15e8)),
            ("[负] 成交额≥2亿", pl.col("amount") >= 2e8),
            ("[负] 开盘≤7%", pl.col("ochg") <= 0.07),
        ]
        for name, c in rows:
            sub = mb.filter(c)
            j = attach_next(df, sub)
            stats(j, name)

    print("\n4) 本策略全量回放")
    out = mod.filter_history(df, base_params)
    print(f"   命中 {out.height} 行")
    if out.height == 0:
        print("   ✗ 命中为 0")
        return 1
    j = attach_next(df, out)
    r_all = stats(j, "全量")

    print("\n5) 基准对照（主板涨停不做任何筛选）")
    mb = df.filter((pl.col("symbol").str.starts_with("60")
                    | pl.col("symbol").str.starts_with("00"))
                   & (pl.col("consecutive_limit_ups") >= 1))
    r_base = stats(attach_next(df, mb), "主板涨停基准")
    if r_all and r_base:
        print(f"   → 超额 {r_all['open'] - r_base['open']:+.2f}pp，"
              f"连板率 {r_all['lb'] - r_base['lb']:+.1f}pp")

    print("\n6) 留出集检验（最后 20% 交易日，参数未在此区间调整）")
    dts = sorted(df["date"].unique().to_list())
    cut = dts[int(len(dts) * 0.8)]
    print(f"   留出区起点 {cut}（之前为搜索区）")
    hold = j.filter(pl.col("date") >= cut)
    dev = j.filter(pl.col("date") < cut)
    stats(dev, "搜索区 前80%")
    stats(hold, "留出区 后20%")
    mbh = mb.filter(pl.col("date") >= cut)
    stats(attach_next(df, mbh), "留出区基准")

    print("\n7) 分年度稳定性")
    for y in sorted(j["date"].dt.year().unique().to_list()):
        g = j.filter(pl.col("date").dt.year() == y)
        if g.height < 20:
            continue
        print(f"   {y}  n={g.height:<5} 次日开盘{g['r_open'].mean():+6.2f}%  "
              f"连板率{g['lianban'].mean() * 100:5.1f}%")

    print("\n8) 逐日秩相关（sel_score vs 次日开盘）")
    rhos = []
    for _, g in j.group_by("date"):
        g = g.drop_nulls(["sel_score", "r_open"])
        if g.height < 8:
            continue
        a = g["sel_score"].rank().to_list()
        b = g["r_open"].rank().to_list()
        n = len(a)
        ma, mb_ = sum(a) / n, sum(b) / n
        num = sum((x - ma) * (y - mb_) for x, y in zip(a, b))
        da = sum((x - ma) ** 2 for x in a) ** 0.5
        db = sum((y - mb_) ** 2 for y in b) ** 0.5
        if da > 0 and db > 0:
            rhos.append(num / (da * db))
    if rhos:
        print(f"   天数={len(rhos)}  rho均值={sum(rhos) / len(rhos):+.4f}  "
              f"正天占比={sum(1 for x in rhos if x > 0) / len(rhos) * 100:.1f}%")

    print("\n9) 健壮性")
    print(f"   空表: {mod.filter_history(df.head(0), {}).height} 行")
    print(f"   无 date 列: {mod.filter_history(df.drop('date'), {}).height} 行")
    for nm, p in [("换手上限=15", {"turnover_max": 15.0}),
                  ("振幅上限=20", {"amplitude_max_pct": 20.0}),
                  ("成交额上限=0(关闭)", {"amount_max_yi": 0.0}),
                  ("权重全给换手", {"w_turnover": 1.0, "w_amplitude": 0.0})]:
        q = dict(base_params)
        q.update(p)
        try:
            print(f"   {nm}: 命中 {mod.filter_history(df, q).height}")
        except Exception as e:
            print(f"   ✗ {nm}: {e}")
            return 1

    print("\n" + "=" * 78)
    ok = (r_all and r_base and r_all["open"] > r_base["open"]
          and r_all["lb"] > r_base["lb"] and not bad)
    hold_ok = hold.height > 100 and hold["r_open"].mean() > 0
    print("结论:", "通过" if (ok and hold_ok) else "存在问题")
    print(f"  超额为正: {ok}   留出区样本{hold.height}且收益为正: {hold_ok}")
    return 0 if (ok and hold_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
