# -*- coding: utf-8 -*-
"""涨停股强度评分 v3 — 修正换手率方向、去除同源因子重复计入。

版本演进（依据 scripts/validate_*.py 的验证，907条 / 10个交易日）：
  v1: 6 因子（时间30/炸板20/换手10/身位15/题材15/量能10）→ rho +0.381
  v2: 砍掉无效因子，但换手率用错形状                      → rho +0.429
  v3: 修正两个 bug                                       → rho +0.436
  v4: 加入连板数因子（12万条样本验证），移除「高位剔除」  ← 当前版本

各因子的证据强度（决定权重置信度）：
  换手率  12万条/1694天/6环境  rho -0.281  强证据
  连板数  12万条/1694天/6环境  rho +0.145  中证据（与换手正交 0.006）
  封板时间 907条/10天/1环境    rho -0.337  弱证据（需分钟数据，无法扩样本）
  炸板次数 907条/10天/1环境    rho -0.276  弱证据（同上）

v4 权重 35/20/25/20 的依据：
  时间+炸板合计 55 分（弱证据，但封板质量是打板核心，保留高权重）
  换手 25 分（强证据，按 |rho| 应得更高，但避免单因子主导）
  连板 20 分（中证据，且与换手正交，提供独立信息）
  时间外推衰减 -0.003（v3 为 +0.027），更稳健。

v2 → v3 修正的两个 BUG：
  BUG1 换手率用「9% 最优」的倒 V 形。真实关系是单调反向：
       原始换手率 rho=-0.283（10/10 天为负），即换手越低次日越好。
       倒 V 形把单调关系扭曲成虚假的 +0.162。
  BUG2 成交额 = 换手率 × 流通市值，两者同源（Spearman 0.607）。
       同时纳入造成权重摊薄，样本外衰减从 +0.057 恶化到 +0.086。

v3 因子集（权重按 |rho| 比例确定 38/31/32）：
  封板时间 38：分钟线首次触及涨停价，越早越好（rho -0.337，0/10 天为正）
  炸板次数 31：封住后实质跌破涨停价的次数，越少越好（rho -0.276）
  换手率   32：单调反向，越低越好（rho -0.283）
  注：换手率与成交额同属「筹码松动度」维度，只取换手率（不受市值影响，更纯）。

因子集选择依据（时间外推衰减，越小越稳健）：
  S1 时间+炸板            衰减 -0.045
  S2 时间+炸板+换手        衰减 +0.057  ← 采用
  S4 +成交额              衰减 +0.086  （同源摊薄，弃用）
  S7 全部6因子            衰减 +0.071

分层收益（S2）：TOP20% 次日开盘 +5.34% → BOT20% +0.65%，连板率 50.8% vs 18.7%。

样本限制：仅 10 个交易日且 9/10 天为 repair（修复期），
是「强初步证据」而非已验证规律。跨市场环境未验证。
"""
import sys
import polars as pl

DATE = sys.argv[1] if len(sys.argv) > 1 else "2026-11-30"
DATA = "D:/TSP/data"
OUT = f"D:/TSP/打板/reports/{DATE.replace('-', '')}"

# ---------- 载入 ----------
# 排除北交所：涨停幅度 30% 与沪深 10%/20% 规则不同，波动率约 2.25 倍
# （实测 次日开盘 std 9.76% vs 4.34%），混入会污染打分。
d = pl.read_parquet(f"{DATA}/kline_daily_enriched/date={DATE}/part.parquet")
d = d.filter(~pl.col("symbol").str.ends_with(".BJ"))
inst = pl.read_parquet(f"{DATA}/instruments/instruments.parquet").select(
    ["symbol", "name", "float_shares"])
d = d.join(inst, on="symbol", how="left")

# 前一日收盘（用于算涨幅、振幅）
import os
all_d = sorted(x.split("=")[1] for x in os.listdir(f"{DATA}/kline_daily_enriched")
               if x.startswith("date="))
i = all_d.index(DATE)
prev_dt = all_d[i - 1]
prev = pl.read_parquet(f"{DATA}/kline_daily_enriched/date={prev_dt}/part.parquet").select(
    ["symbol", pl.col("close").alias("prev_close")])
d = d.join(prev, on="symbol", how="left")

d = d.with_columns([
    (pl.col("close") / pl.col("prev_close") - 1).mul(100).alias("pct"),
    (pl.col("float_shares") * pl.col("close") / 1e8).round(1).alias("float_cap_yi"),
    (pl.col("amount") / 1e8).round(2).alias("amount_yi"),
    pl.col("name").str.contains("ST").alias("is_st"),
    ((pl.col("high") - pl.col("low")) / pl.col("prev_close") * 100).round(2).alias("amplitude"),
])

# ---------- 一字板判定 ----------
# 严格一字：全天无波动（high == low），开盘即涨停且从未打开 -> 一定买不进。
# 近似一字：开盘即涨停（open == high）且全天振幅 < 1% -> 实质也是开盘封死，
#           盘中的 0.3% 抖动是撮合噪声，普通账户基本排不上（如云鼎科技 000409：
#           open=8.93 high=8.93 low=8.90，振幅 0.34%，全天 223 根分钟价只有一个值）。
AMP_PCT = (pl.col("high") - pl.col("low")) / pl.col("low") * 100
d = d.with_columns([
    ((pl.col("high") - pl.col("low")) <= 0.011).alias("is_yizi_strict"),
    ((pl.col("open") >= pl.col("high") - 0.011) & (AMP_PCT < 1.0)).alias("is_yizi_near"),
    AMP_PCT.round(2).alias("amp_pct"),
])
d = d.with_columns(
    (pl.col("is_yizi_strict") | pl.col("is_yizi_near")).alias("is_yizi"))

lu = d.filter(pl.col("consecutive_limit_ups") >= 1)
lu_syms = lu["symbol"].to_list()
print(f"[{DATE}] 涨停数: {lu.height}  (前一日 {prev_dt})")

# ---------- 分钟级封板质量 ----------
m = pl.read_parquet(f"{DATA}/kline_minute/date={DATE}/part.parquet")
m = m.filter(pl.col("symbol").is_in(lu_syms))
m = m.filter((pl.col("datetime").dt.hour().cast(pl.Int32) * 60
              + pl.col("datetime").dt.minute().cast(pl.Int32)).is_between(571, 900))
hi = lu.select(["symbol", pl.col("high").alias("day_high")])
m = m.join(hi, on="symbol", how="left").sort(["symbol", "datetime"])
m = m.with_columns([
    (pl.col("close") >= pl.col("day_high") - 0.011).alias("sealed"),
    (pl.col("low") < pl.col("day_high") * 0.997).alias("opened"),
])

rows = []
for g in m.partition_by("symbol", maintain_order=True):
    sealed, opened = g["sealed"].to_list(), g["opened"].to_list()
    times, amts = g["datetime"].to_list(), g["amount"].to_list()
    n = len(sealed)
    if n == 0:
        continue
    fi = next((j for j, s in enumerate(sealed) if s), None)
    # 炸板次数：封住 → 实质破板 的转换次数
    breaks, was = 0, False
    for j in range(n):
        if sealed[j]:
            was = True
        elif was and opened[j]:
            breaks += 1
            was = False
    tot = sum(a or 0 for a in amts)
    rows.append({
        "symbol": g["symbol"][0],
        "first_seal": times[fi].strftime("%H:%M") if fi is not None else None,
        "first_seal_min": fi + 1 if fi is not None else 999,
        "breaks": breaks,
        "seal_amt_ratio": round(sum((a or 0) for a, s in zip(amts, sealed) if s) / tot, 4) if tot else 0.0,
    })

res = lu.join(pl.DataFrame(rows), on="symbol", how="left").with_columns([
    pl.col("breaks").fill_null(99),
    pl.col("first_seal_min").fill_null(999),
    pl.col("seal_amt_ratio").fill_null(0.0),
])

# ---------- 题材标签（仅作展示，不参与打分）----------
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
member_cnt = gn.group_by("c").agg(pl.len().alias("members"))
lu_gn = gn.filter(pl.col("symbol").is_in(lu_syms))
lu_cnt = lu_gn.group_by("c").agg(pl.len().alias("lu_n"))
concept_stat = (member_cnt.join(lu_cnt, on="c", how="left")
                .with_columns(pl.col("lu_n").fill_null(0))
                .filter(pl.col("lu_n") >= 3)
                .with_columns((pl.col("lu_n") / pl.col("members")).round(3).alias("density"))
                .sort(["density", "lu_n"], descending=[True, True]))
# 概念主线表统一在文末用中文列名写出

best = (lu_gn.join(concept_stat.select(["c", "lu_n", "density"]), on="c", how="inner")
        .sort(["density", "lu_n"], descending=[True, True])
        .group_by("symbol").agg([
            pl.col("c").first().alias("main_concept"),
            pl.col("lu_n").first().alias("concept_lu_n"),
            pl.col("density").first().alias("concept_density"),
        ]))
res = res.join(best, on="symbol", how="left").with_columns([
    pl.col("main_concept").fill_null("-"),
    pl.col("concept_lu_n").fill_null(0),
    pl.col("concept_density").fill_null(0.0),
])

# ---------- 近5日涨幅（风险标记用）----------
k = d.select(["symbol", pl.col("close").alias("c0")])
for j in range(1, 5):
    if i - j < 0:
        break
    p = pl.read_parquet(f"{DATA}/kline_daily_enriched/date={all_d[i - j]}/part.parquet").select(
        ["symbol", pl.col("close").alias(f"c{j}")])
    k = k.join(p, on="symbol", how="left")
k = k.with_columns(((pl.col("c0") / pl.col("c4") - 1) * 100).round(1).alias("gain_4d"))
res = res.join(k.select(["symbol", "gain_4d"]), on="symbol", how="left")

# ---------- 基本面 + 龙虎榜（参考，不参与打分）----------
# 打板是情绪驱动，基本面不作筛选条件，但巨亏/高负债是重要风险提示。
try:
    import sys as _sys
    _sys.path.insert(0, "D:/TSP/打板/scripts")
    from fundamental import load_financials, load_lhb

    fin = load_financials().select([
        "symbol", "eps_basic", "roe", "revenue_yoy", "net_income_yoy",
        "gross_margin", "debt_to_asset_ratio"])
    res = res.join(fin, on="symbol", how="left")

    lhb = load_lhb()
    if lhb.height:
        # 取最近一个交易日该股的龙虎榜记录
        lhb_last = (lhb.sort("date", descending=True)
                    .group_by("symbol").first()
                    .select(["symbol", pl.col("net_value_yi").alias("lhb_net_yi"),
                             pl.col("limit_reason").alias("lhb_reason"),
                             pl.col("hot_seats").alias("lhb_seats")]))
        res = res.join(lhb_last, on="symbol", how="left")
    else:
        res = res.with_columns([pl.lit(None).alias("lhb_net_yi"),
                                pl.lit("").alias("lhb_reason"),
                                pl.lit("").alias("lhb_seats")])
except Exception as e:
    print(f"[warn] 基本面/龙虎榜载入失败: {e}")
    res = res.with_columns([
        pl.lit(None).cast(pl.Float64).alias("eps_basic"),
        pl.lit(None).cast(pl.Float64).alias("roe"),
        pl.lit(None).cast(pl.Float64).alias("net_income_yoy"),
        pl.lit(None).cast(pl.Float64).alias("gross_margin"),
        pl.lit(None).cast(pl.Float64).alias("debt_to_asset_ratio"),
        pl.lit(None).cast(pl.Float64).alias("lhb_net_yi"),
        pl.lit("").alias("lhb_reason"), pl.lit("").alias("lhb_seats"),
    ])

# 基本面风险提示（不参与打分，只标记）
res = res.with_columns([
    pl.when(pl.col("eps_basic").is_not_null() & (pl.col("eps_basic") < 0)
            & (pl.col("net_income_yoy") < -50)).then(pl.lit("业绩亏损"))
    .when(pl.col("debt_to_asset_ratio") > 80).then(pl.lit("高负债"))
    .when(pl.col("net_income_yoy") < -100).then(pl.lit("净利大幅下滑"))
    .otherwise(pl.lit("")).alias("fund_risk"),
])

# ---------- v4 评分：加入连板数（12万条样本验证）----------
# 依据 scripts/validate_daily_large.py：
#   连板数与换手率近乎正交（相关 0.006），是独立第二维度
#   12万条样本：1板 +1.87% → 2板 +3.09% → 3板 +3.84% → 6板 +4.94%（严格单调）
#   低换手条件下风险反而下降：6板+ 的 5%分位 = +1.16%（95%情况次日高开）
#   v3 把 ≥5板 当「高位风险」剔除是错的，日线级数据不支持这个假设
n = res.height
res = res.with_columns([
    # 封板时间 35：分钟序号越小越好
    (pl.col("first_seal_min").rank(method="average", descending=True) / n * 35).alias("s_time"),
    # 炸板次数 20：越少越好
    (pl.col("breaks").rank(method="average", descending=True) / n * 20).alias("s_break"),
    # 换手率 25：单调反向，越低越好
    (pl.col("turnover_rate").rank(method="average", descending=True) / n * 25).alias("s_turn"),
    # 连板数 20：越高越好（12万条样本，rho +0.145，与换手正交）
    (pl.col("consecutive_limit_ups").rank(method="average", descending=False) / n * 20).alias("s_board"),
])
res = res.with_columns([
    pl.col(c).round(1).alias(c) for c in ["s_time", "s_break", "s_turn", "s_board"]
])
raw = (pl.col("s_time") + pl.col("s_break") + pl.col("s_turn") + pl.col("s_board")).round(1)

# ---------- 强度分与可买性分离（v5）----------
# 背景：v4 把「强度」和「可买性」混在一个分数里，一字板 × 0.4 后
#       强度最强的票（4板一字）反而排到 BOT20%。
#       12-02 验证：拓维信息强度全场前列，但 score=28.3 排最低，当日 +8.10%。
#
# v5 拆成三个独立字段：
#   score   纯强度分（不打折，反映「这票有多强」）
#   tradable 可买性标注（反映「今天能不能买到」）
#   score_ok 可买池内的重新排名（只在 tradable=="可" 的子集里按强度排名）
#
# 注意口径：涨停 = 买不进（买单排队在后），跌停 = 卖不掉。

# 1) 可买性标注
res = res.with_columns([
    pl.when(pl.col("is_yizi_strict")).then(pl.lit("买不进-严格一字"))
    .when(pl.col("is_yizi_near")).then(pl.lit("买不进-近似一字"))
    .when(pl.col("amount_yi") < 0.5).then(pl.lit("偏难-成交额<0.5亿"))
    .when(pl.col("amount_yi") < 1).then(pl.lit("偏难-成交额<1亿"))
    .otherwise(pl.lit("可")).alias("tradable"),
])

# 2) 强度分：不打折
res = res.with_columns([
    raw.alias("score"),
    pl.col("tradable").str.starts_with("可").alias("is_tradable"),
])

# 3) 可买池内重新排名（0~100，只在可买子集里算）
#    用 percent_rank 让分数落在 0~100，便于跨日比较
n_ok = res.filter(pl.col("is_tradable")).height
if n_ok > 1:
    ok_rank = (res.filter(pl.col("is_tradable"))
                  .select(["symbol", (pl.col("score").rank(method="average") / n_ok * 100)
                           .round(1).alias("score_ok")]))
    res = res.join(ok_rank, on="symbol", how="left")
else:
    res = res.with_columns(pl.lit(None).cast(pl.Float64).alias("score_ok"))

# ---------- 判定（一字板保留但明确标注，按用户要求）----------
res = res.with_columns([
    pl.when(pl.col("is_st")).then(pl.lit("ST剔除"))
    .when(pl.col("is_yizi_strict")).then(pl.lit("一字板-买不进"))
    .when(pl.col("is_yizi_near")).then(pl.lit("近似一字-买不进"))
    .when(pl.col("breaks") >= 3).then(pl.lit("反复炸板"))
    .when(pl.col("first_seal_min") >= 180).then(pl.lit("尾盘封"))
    .when(pl.col("turnover_rate") > 30).then(pl.lit("换手过高"))
    .when(pl.col("float_cap_yi") > 500).then(pl.lit("盘子过大"))
    .when(pl.col("amount_yi") < 1).then(pl.lit("量能不足"))
    .otherwise(pl.lit("可参与")).alias("verdict")
])

cols = ["symbol", "name", "pct", "close", "float_cap_yi", "amount_yi", "turnover_rate",
        "consecutive_limit_ups", "first_seal", "breaks", "amplitude", "amp_pct", "gain_4d",
        "main_concept", "concept_lu_n", "concept_density",
        "eps_basic", "roe", "net_income_yoy", "gross_margin", "debt_to_asset_ratio",
        "fund_risk", "lhb_net_yi", "lhb_reason", "lhb_seats",
        "s_time", "s_break", "s_turn", "s_board",
        "score", "score_ok", "tradable", "verdict"]
final = res.select(cols).sort("score", descending=True)
# 中文列名 + UTF-8 BOM（AGENTS.md 2.4）
from csv_zh import write_csv_zh
write_csv_zh(final, f"{OUT}_limitup_scored.csv")
write_csv_zh(concept_stat, f"{OUT}_concept_mainline.csv")

print(f"可参与: {final.filter(pl.col('verdict') == '可参与').height} / {final.height}")
print(f"可买池(可参与且可买): {final.filter((pl.col('verdict') == '可参与') & (pl.col('tradable') == '可')).height}")
print("\n=== 判定分布 ===")
print(final.group_by("verdict").len().sort("len", descending=True).write_csv(None))
print("=== 可买池 TOP 15（按 score_ok 排）===")
print(final.filter(pl.col("tradable") == "可").sort("score_ok", descending=True).head(15).select(
    ["symbol", "name", "consecutive_limit_ups", "first_seal", "breaks",
     "turnover_rate", "main_concept", "score"]).write_csv(None))
print(f"\n输出: {OUT}_limitup_scored.csv / {OUT}_concept_mainline.csv")
