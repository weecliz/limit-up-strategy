# -*- coding: utf-8 -*-
"""2026-11-30 涨停股强度评分：主线用「涨停密度」识别，个股评分用分位数标准化。"""
import polars as pl

DATA = "D:/TSP/data"
DATE = "2026-11-30"
OUT = "D:/TSP/打板/reports/20261130"

d = pl.read_parquet(f"{DATA}/kline_daily_enriched/date={DATE}/part.parquet")
inst = pl.read_parquet(f"{DATA}/instruments/instruments.parquet").select(
    ["symbol", "name", "float_shares"]
)
prev = pl.read_parquet(f"{DATA}/kline_daily_enriched/date=2026-11-27/part.parquet").select(
    ["symbol", pl.col("close").alias("prev_close")]
)
d = d.join(inst, on="symbol", how="left").join(prev, on="symbol", how="left")
d = d.with_columns([
    (pl.col("close") / pl.col("prev_close") - 1).mul(100).alias("pct"),
    (pl.col("float_shares") * pl.col("close") / 1e8).round(1).alias("float_cap_yi"),
    (pl.col("amount") / 1e8).round(2).alias("amount_yi"),
    pl.col("name").str.contains("ST").alias("is_st"),
])

lu = d.filter(pl.col("consecutive_limit_ups") >= 1)
lu_syms = lu["symbol"].to_list()
print("涨停数:", lu.height)

# ---------- 分钟级封板质量 ----------
m = pl.read_parquet(f"{DATA}/kline_minute/date={DATE}/part.parquet")
m = m.filter(pl.col("symbol").is_in(lu_syms))
m = m.filter(
    (pl.col("datetime").dt.hour().cast(pl.Int32) * 60
     + pl.col("datetime").dt.minute().cast(pl.Int32)).is_between(571, 900)
)
hi = lu.select(["symbol", pl.col("high").alias("day_high")])
m = m.join(hi, on="symbol", how="left").sort(["symbol", "datetime"])
m = m.with_columns([
    (pl.col("close") >= pl.col("day_high") - 0.011).alias("sealed"),
    (pl.col("low") < pl.col("day_high") * 0.997).alias("opened"),
])

rows = []
for g in m.partition_by("symbol", maintain_order=True):
    sym = g["symbol"][0]
    sealed, opened = g["sealed"].to_list(), g["opened"].to_list()
    times, amts = g["datetime"].to_list(), g["amount"].to_list()
    n = len(sealed)
    if n == 0:
        continue
    fi = next((i for i, s in enumerate(sealed) if s), None)
    breaks, was = 0, False
    for i in range(n):
        if sealed[i]:
            was = True
        elif was and opened[i]:
            breaks += 1
            was = False
    tot = sum(a or 0 for a in amts)
    rows.append({
        "symbol": sym,
        "first_seal": times[fi].strftime("%H:%M") if fi is not None else None,
        "first_seal_min": fi + 1 if fi is not None else 999,
        "breaks": breaks,
        "last_seal_min": (max(i for i, s in enumerate(sealed) if s) + 1) if fi is not None else 999,
        "seal_amt_ratio": round(sum((a or 0) for a, s in zip(amts, sealed) if s) / tot, 4) if tot else 0.0,
    })
q = pl.DataFrame(rows)
res = lu.join(q, on="symbol", how="left").with_columns([
    pl.col("breaks").fill_null(99),
    pl.col("first_seal_min").fill_null(999),
    pl.col("last_seal_min").fill_null(999),
    pl.col("seal_amt_ratio").fill_null(0.0),
])

# ---------- 概念：区分「大标签」与「细分主线」----------
GENERIC = {
    "融资融券", "转融通", "沪股通", "深股通", "富时罗素概念", "MSCI概念", "标普道琼斯A股",
    "证金持股", "汇金持股", "社保重仓", "QFII重仓", "基金重仓", "预盈预增", "业绩预增",
    "高送转", "破净股", "参股新三板", "股权转让(并购重组)", "举牌", "央企国企改革",
    "地方国资改革", "央企改革", "国企改革", "创投", "新股与次新股", "次新股", "壳资源",
    "ST板块", "股权激励", "回购增持", "增持回购", "专精特新", "2026中报预增", "2026中报预减",
}
gn = pl.read_parquet(f"{DATA}/ext_data/ext_gn_ths/part.parquet")
ccol = [c for c in gn.columns if "概念" in c][0]
gn = (gn.select([pl.col("symbol"), pl.col(ccol).alias("c")])
        .with_columns(pl.col("c").str.split(";")).explode("c")
        .filter(pl.col("c").is_not_null() & (pl.col("c") != ""))
        .filter(~pl.col("c").is_in(list(GENERIC))))

# 每个概念的成分股总数（全市场）与涨停数 → 涨停密度
member_cnt = gn.group_by("c").agg(pl.len().alias("members"))
lu_gn = gn.filter(pl.col("symbol").is_in(lu_syms))
lu_cnt = lu_gn.group_by("c").agg(pl.len().alias("lu_n"))
concept_stat = (member_cnt.join(lu_cnt, on="c", how="left")
                .with_columns(pl.col("lu_n").fill_null(0))
                .filter(pl.col("lu_n") >= 3)  # 至少 3 家涨停才算候选主线
                .with_columns((pl.col("lu_n") / pl.col("members")).round(3).alias("density"))
                .sort(["density", "lu_n"], descending=[True, True]))
concept_stat.write_csv(f"{OUT}_concept_mainline.csv")
print("候选主线概念数:", concept_stat.height)

# 个股归属：取该股所在概念中「density 最高且 lu_n>=3」的一个作为主线标签
tagged = lu_gn.join(concept_stat.select(["c", "lu_n", "density"]), on="c", how="inner")
best = (tagged.sort(["density", "lu_n"], descending=[True, True])
        .group_by("symbol").agg([
            pl.col("c").first().alias("main_concept"),
            pl.col("lu_n").first().alias("concept_lu_n"),
            pl.col("density").first().alias("concept_density"),
            pl.len().alias("concept_hot_cnt"),
        ]))
res = res.join(best, on="symbol", how="left").with_columns([
    pl.col("main_concept").fill_null("-"),
    pl.col("concept_lu_n").fill_null(0),
    pl.col("concept_density").fill_null(0.0),
    pl.col("concept_hot_cnt").fill_null(0),
])

# ---------- 形态 / 位置 ----------
res = res.with_columns([
    # 一字板：全天无波动（高低价相同），开盘即封且从未打开
    ((pl.col("high") - pl.col("low")) <= 0.011).alias("is_yizi"),
    ((pl.col("high") - pl.col("low")) / pl.col("prev_close") * 100).round(2).alias("amplitude"),
])
k = d.select(["symbol", pl.col("close").alias("c0")])
for i, dt in enumerate(["2026-11-27", "2026-11-26", "2026-11-25", "2026-11-24"], start=1):
    p = pl.read_parquet(f"{DATA}/kline_daily_enriched/date={dt}/part.parquet").select(
        ["symbol", pl.col("close").alias(f"c{i}")])
    k = k.join(p, on="symbol", how="left")
res = res.join(
    k.with_columns(((pl.col("c0") / pl.col("c4") - 1) * 100).round(1).alias("gain_4d"))
     .select(["symbol", "gain_4d"]), on="symbol", how="left")

# ---------- 评分（分位数标准化，0~100）----------
def rk(col, lower_better=True):
    return pl.col(col).rank(method="average", descending=lower_better) / pl.len()

res = res.with_columns([
    (rk("first_seal_min", True) * 30).alias("s_time"),      # 封板时间 30
    (rk("breaks", True) * 20).alias("s_break"),             # 炸板 20
    ((1 - ((pl.col("turnover_rate") - 9).abs() / 25).clip(0, 1)) * 10).alias("s_turn"),
    (pl.when(pl.col("consecutive_limit_ups").is_in([2, 3])).then(15.0)
       .when(pl.col("consecutive_limit_ups") == 1).then(11.0)
       .when(pl.col("consecutive_limit_ups") == 4).then(7.0)
       .otherwise(2.0)).alias("s_board"),
    (rk("concept_density", False) * 15).alias("s_concept"),  # 题材密度分位
    (rk("amount", False) * 10).alias("s_amt"),
])
res = res.with_columns([
    pl.col(c).round(1).alias(c) for c in ["s_time", "s_break", "s_turn", "s_board", "s_concept", "s_amt"]
])
res = res.with_columns(
    (pl.col("s_time") + pl.col("s_break") + pl.col("s_turn")
     + pl.col("s_board") + pl.col("s_concept") + pl.col("s_amt")).round(1).alias("score")
)

res = res.with_columns([
    pl.when(pl.col("is_st")).then(pl.lit("ST剔除"))
    .when(pl.col("is_yizi")).then(pl.lit("一字板"))
    .when(pl.col("consecutive_limit_ups") >= 4).then(pl.lit("高位≥4板"))
    .when(pl.col("breaks") >= 3).then(pl.lit("反复炸板"))
    .when(pl.col("first_seal_min") >= 180).then(pl.lit("尾盘封"))
    .when(pl.col("turnover_rate") > 30).then(pl.lit("换手过高"))
    .when(pl.col("float_cap_yi") > 500).then(pl.lit("盘子过大"))
    .when(pl.col("amount_yi") < 1).then(pl.lit("量能不足"))
    .otherwise(pl.lit("可参与")).alias("verdict")
])

cols = ["symbol", "name", "pct", "close", "float_cap_yi", "amount_yi", "turnover_rate",
        "consecutive_limit_ups", "first_seal", "last_seal_min", "breaks", "amplitude", "gain_4d",
        "main_concept", "concept_lu_n", "concept_density", "concept_hot_cnt",
        "s_time", "s_break", "s_turn", "s_board", "s_concept", "s_amt", "score", "verdict"]
final = res.select(cols).sort("score", descending=True)
final.write_csv(f"{OUT}_limitup_scored.csv")

print("\n=== 判定分布 ===")
print(final.group_by("verdict").len().sort("len", descending=True).write_csv(None))
print("=== 主线概念 TOP 20（按涨停密度）===")
print(concept_stat.head(20).write_csv(None))
print("=== 主线概念 TOP 12（按涨停家数）===")
print(concept_stat.sort("lu_n", descending=True).head(12).write_csv(None))
