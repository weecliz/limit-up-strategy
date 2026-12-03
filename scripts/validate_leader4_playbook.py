# -*- coding: utf-8 -*-
"""龙头战法 · 第四步：按用户实际打法口径验证。

从同花顺 blockstockV3.xml 读到的真实选股条件是：
  「打1进2」：主板，非 st，首板股票
  「打2进3」：非科创板，不是北交所，2 连板，连续放量，2 板放量，不是一字涨停，不是 st 股

也就是买第 2 个板、第 3 个板。对到本仓库面板：
  面板每行 = 「某票某日涨停，以该日收盘价（涨停价）买入，次日开盘卖出」
  所以「打1进2」= 筛板数==2 的行；「打2进3」= 筛板数==3 的行。

本步加上用户已有的硬条件（主板/非ST/非一字/连续放量），并检验：
  1. 加不加「龙头」标签，收益差多少
  2. 连续放量这个条件有没有用
  3. 策略容量（每天能出几只）是否够
"""
import polars as pl
import numpy as np

DATA = "D:/TSP/data"
p = pl.read_parquet("D:/TSP/打板/reports/_leader_panel.parquet")

# ---------- 补字段：名称(ST)、流通市值、量能比 ----------
inst = pl.read_parquet(f"{DATA}/instruments/instruments.parquet").select(
    ["symbol", "name", "float_shares"])
p = p.join(inst, on="symbol", how="left")
p = p.with_columns([
    pl.col("name").str.contains("ST").fill_null(False).alias("is_st"),
    (pl.col("close") * pl.col("float_shares") / 1e8).alias("cap_yi"),
])

# 连续放量：当日成交额 / 前一日成交额。需要前一日的 amount。
lf = pl.scan_parquet(f"{DATA}/kline_daily_enriched/**/*.parquet", hive_partitioning=True)
amt = lf.select(["symbol", "date", "amount"]).collect().with_columns(
    pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
amt = amt.sort(["symbol", "date"]).with_columns(
    pl.col("amount").shift(1).over("symbol").alias("amt_prev"),
    pl.col("amount").shift(2).over("symbol").alias("amt_prev2"))
p = p.join(amt.select(["symbol", "date", "amt_prev", "amt_prev2"]), on=["symbol", "date"], how="left")
p = p.with_columns([
    (pl.col("amt_yi") * 1e8 / pl.col("amt_prev")).alias("vol_ratio"),
    # 连续放量：今日 > 昨日 > 前日
    ((pl.col("amt_prev") > pl.col("amt_prev2"))).alias("vol_up_chain"),
])

# ---------- 用户打法的硬门槛 ----------
def base_conds(df):
    """用户已有条件：主板、非ST、非一字、有量。"""
    return (
        (~pl.col("is_st"))
        & (~pl.col("yizi"))
        & (pl.col("amt_yi") >= 1.0)
        & (pl.col("symbol").str.starts_with("60") | pl.col("symbol").str.starts_with("00")
           | pl.col("symbol").str.starts_with("30"))
    )


print("=" * 100)
print("1. 按板数（用户打法核心）· 全市场基准 vs 主线龙头")
print("=" * 100)
recs = []
for b in range(1, 9):
    for lab, cond in [("全市场涨停", pl.lit(True)),
                      ("L2主线龙头", pl.col("tag") == "L2主线龙头"),
                      ("L3主线内最高板", pl.col("tag") == "L3主线内最高板")]:
        s = p.filter((pl.col("consecutive_limit_ups") == b) & base_conds(p) & cond)
        if s.height < 10:
            continue
        g = s["r_gap"].drop_nulls()
        recs.append({"板数": b, "口径": lab, "n": s.height,
                     "次日高开%": round(g.mean(), 2),
                     "高开率": round((g > 0).mean(), 3),
                     "中位数%": round(g.median(), 2),
                     "5%分位%": round(np.percentile(g.to_numpy(), 5), 2)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("2. 连续放量条件是否有效（在 2板/3板 候选上分别看开/关）")
print("=" * 100)
recs = []
for b in (2, 3, 4):
    for vlab, vcond in [("不限量能", pl.lit(True)),
                        ("今日放量>昨日", pl.col("vol_ratio") > 1),
                        ("连续放量(今日>昨>前)", pl.col("vol_up_chain")),
                        ("缩量(<0.8)", pl.col("vol_ratio") < 0.8)]:
        s = p.filter((pl.col("consecutive_limit_ups") == b) & base_conds(p) & vcond)
        if s.height < 10:
            continue
        g = s["r_gap"].drop_nulls()
        recs.append({"板数": b, "量能条件": vlab, "n": s.height,
                     "次日高开%": round(g.mean(), 2),
                     "高开率": round((g > 0).mean(), 3),
                     "中位数%": round(g.median(), 2)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("3. 「打1进2」完整规则：2板 且 用户全条件，加/不加主线")
print("=" * 100)
recs = []
combos = {
    "2板+基础": (pl.col("consecutive_limit_ups") == 2),
    "2板+基础+连续放量": (pl.col("consecutive_limit_ups") == 2) & pl.col("vol_up_chain"),
    "2板+基础+连续放量+主线龙头": (pl.col("consecutive_limit_ups") == 2) & pl.col("vol_up_chain")
                                   & (pl.col("tag") == "L2主线龙头"),
    "2板+基础+连续放量+主线内": (pl.col("consecutive_limit_ups") == 2) & pl.col("vol_up_chain")
                                 & (pl.col("tag") == "L3主线内最高板"),
}
for lab, c in combos.items():
    s = p.filter(base_conds(p) & c)
    g = s["r_gap"].drop_nulls()
    recs.append({"规则": lab, "n": s.height, "天数": s["date"].n_unique(),
                 "日均选出": round(s.height / max(s["date"].n_unique(), 1), 2),
                 "次日高开%": round(g.mean(), 2),
                 "高开率": round((g > 0).mean(), 3),
                 "中位数%": round(g.median(), 2),
                 "5%分位%": round(np.percentile(g.to_numpy(), 5), 2),
                 "亏超5%占比": round((g < -5).mean(), 3)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("4. 「打2进3」完整规则：3板 且 用户全条件")
print("=" * 100)
recs = []
combos3 = {
    "3板+基础": (pl.col("consecutive_limit_ups") == 3),
    "3板+基础+连续放量": (pl.col("consecutive_limit_ups") == 3) & pl.col("vol_up_chain"),
    "3板+基础+连续放量+主线龙头": (pl.col("consecutive_limit_ups") == 3) & pl.col("vol_up_chain")
                                   & (pl.col("tag") == "L2主线龙头"),
    "3板+基础+连续放量+主线内": (pl.col("consecutive_limit_ups") == 3) & pl.col("vol_up_chain")
                                 & (pl.col("tag") == "L3主线内最高板"),
}
for lab, c in combos3.items():
    s = p.filter(base_conds(p) & c)
    g = s["r_gap"].drop_nulls()
    recs.append({"规则": lab, "n": s.height, "天数": s["date"].n_unique(),
                 "日均选出": round(s.height / max(s["date"].n_unique(), 1), 2),
                 "次日高开%": round(g.mean(), 2),
                 "高开率": round((g > 0).mean(), 3),
                 "中位数%": round(g.median(), 2),
                 "5%分位%": round(np.percentile(g.to_numpy(), 5), 2),
                 "亏超5%占比": round((g < -5).mean(), 3)})
print(pl.DataFrame(recs).write_csv(None))

print("\n" + "=" * 100)
print("5. 流出市值分层（小盘 vs 大盘）")
print("=" * 100)
recs = []
for b in (2, 3):
    for lab, cond in [("<30亿", pl.col("cap_yi") < 30),
                      ("30-80亿", pl.col("cap_yi").is_between(30, 80)),
                      ("80-200亿", pl.col("cap_yi").is_between(80, 200)),
                      (">200亿", pl.col("cap_yi") > 200)]:
        s = p.filter((pl.col("consecutive_limit_ups") == b) & base_conds(p) & cond)
        if s.height < 10:
            continue
        g = s["r_gap"].drop_nulls()
        recs.append({"板数": b, "流通市值": lab, "n": s.height,
                     "次日高开%": round(g.mean(), 2),
                     "高开率": round((g > 0).mean(), 3),
                     "中位数%": round(g.median(), 2)})
print(pl.DataFrame(recs).write_csv(None))
