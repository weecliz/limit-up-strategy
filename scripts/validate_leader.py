# -*- coding: utf-8 -*-
"""龙头信号验证：先证明「龙头」有超额，再谈策略形态。

验证对象是三种「龙头」口径，全部只用 T 日收盘后的可得信息：
  L1 全场最高板   当日 consecutive_limit_ups 最大的票（打板圈最通用的「总龙头」）
  L2 主线龙头     mainline_history 中 T 日概念 rank1 板块的 leader_symbol
  L3 主线内最高板  概念 rank1 板块成员里，T 日板数最高的票

对照组（基准）：
  全部涨停股          同一天所有涨停股的均值，代表「随机打一个板」
  同板数涨停股        只取板数与 L1 相同的涨停股，剔除「高位」这个混杂因素

口径（与仓库既有约定一致）：
  入场 = T+1 开盘价（TSP 引擎拒绝在涨停价成交，打板没有可回测的成交假设）
  收益 = T+1 收盘 / T+1 开盘 - 1（隔日）；另报 T+1 开盘高开幅度与 T+2 收益
  北交所已剔除（涨跌停 30% 规则不同）

输出 reports/_leader_panel.parquet 供后续策略回测复用。
"""
import polars as pl

DATA = "D:/TSP/data"
OUT = "D:/TSP/打板/reports/_leader_panel.parquet"

# ---------- 日线面板 ----------
lf = pl.scan_parquet(f"{DATA}/kline_daily_enriched/**/*.parquet",
                     hive_partitioning=True)
base = lf.select(["symbol", "date", "open", "high", "low", "close", "amount",
                  "turnover_rate", "consecutive_limit_ups"]).collect()
base = base.filter(~pl.col("symbol").str.ends_with(".BJ"))
base = base.with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
print(f"日线面板: {base.height} 行 / {base['date'].n_unique()} 天")

# 前复权收盘用于算涨幅；开盘用同一口径，跨复权不混用
base = base.sort(["symbol", "date"]).with_columns([
    pl.col("close").shift(-1).over("symbol").alias("n_open"),
    pl.col("close").shift(-1).over("symbol").alias("_n_close_raw"),
    pl.col("open").shift(-1).over("symbol").alias("_n_open_raw"),
    pl.col("close").shift(-2).over("symbol").alias("_n2_close_raw"),
    pl.col("consecutive_limit_ups").shift(-1).over("symbol").alias("n_board"),
    pl.col("close").shift(1).over("symbol").alias("prev_close"),
])
# 统一用复权价：n_open 取自 close 序列更稳，改用 open 序列
base = base.with_columns([
    pl.col("open").shift(-1).over("symbol").alias("n_open"),
    pl.col("close").shift(-1).over("symbol").alias("n_close"),
    pl.col("close").shift(-2).over("symbol").alias("n2_close"),
])

# ---------- 市场环境 ----------
rg = (pl.read_parquet(f"{DATA}/regime_history/part.parquet")
      .with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
      .select(["date", "phase", "state", pl.col("score").alias("mkt_score"),
               "limit_up", "seal_rate", "max_consecutive"]))

# ---------- 主线 ----------
ml = (pl.read_parquet(f"{DATA}/mainline_history/part.parquet")
      .with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date")))

# ---------- 硬条件：T 日必须涨停且可买 ----------
# 一字板/近似一字板当日买不进，作为「信号」仍有效，但要单独标注
d = base.join(rg, on="date", how="left")
d = d.filter(pl.col("prev_close").is_not_null() & pl.col("n_open").is_not_null())
d = d.with_columns([
    ((pl.col("high") - pl.col("low")) <= 0.011).alias("yizi_strict"),
    (((pl.col("open") >= pl.col("high") - 0.011))
     & (((pl.col("high") - pl.col("low")) / pl.col("low") * 100) < 1.0)).alias("yizi_near"),
    (pl.col("close") / pl.col("high")).alias("seal_soft"),
    ((pl.col("high") - pl.col("low")) / pl.col("prev_close") * 100).alias("amp"),
    (pl.col("amount") / 1e8).alias("amt_yi"),
    # 入场 T+1 开盘，出场 T+1 收盘
    (pl.col("n_open") / pl.col("close") - 1).mul(100).alias("r_gap"),
    (pl.col("n_close") / pl.col("n_open") - 1).mul(100).alias("r_d1"),
    (pl.col("n2_close") / pl.col("n_open") - 1).mul(100).alias("r_d2"),
    (pl.col("n_board") >= 2).alias("next_lianban"),
])
d = d.with_columns((pl.col("yizi_strict") | pl.col("yizi_near")).alias("yizi"))
lu = d.filter(pl.col("consecutive_limit_ups") >= 1)
print(f"涨停样本: {lu.height} 条 / {lu['date'].n_unique()} 天")

# ---------- L1 全场最高板 ----------
# 同日最高板并列时全部保留（并列 = 分歧，不能事后挑一个）
day_max = lu.group_by("date").agg(pl.col("consecutive_limit_ups").max().alias("mx"))
l1 = lu.join(day_max, on="date").filter(
    pl.col("consecutive_limit_ups") == pl.col("mx")).with_columns(pl.lit("L1全场最高板").alias("tag"))

# ---------- L2/L3 主线龙头 ----------
c1 = ml.filter((pl.col("kind") == "concept") & (pl.col("rank") == 1)).select(
    ["date", pl.col("member").alias("main_concept"), pl.col("leader_symbol"),
     pl.col("limit_up_count").alias("mc_lu"), pl.col("max_boards").alias("mc_maxb"),
     pl.col("score").alias("mc_score")]
)
i1 = ml.filter((pl.col("kind") == "industry") & (pl.col("rank") == 1)).select(
    ["date", pl.col("member").alias("main_industry"), pl.col("leader_symbol").alias("ind_leader"),
     pl.col("max_boards").alias("ind_maxb")])
d = d.join(c1, on="date", how="left").join(i1, on="date", how="left")

l2 = lu.join(c1, on="date", how="left").filter(
    pl.col("symbol") == pl.col("leader_symbol")).with_columns(
    pl.lit("L2主线龙头").alias("tag"))

# L3：概念 rank1 板块成员里板数最高者
gn = pl.read_parquet(f"{DATA}/ext_data/ext_gn_ths/part.parquet")
gcol = [c for c in gn.columns if "概念" in c][0]
gn = (gn.select([pl.col("symbol"), pl.col(gcol).alias("c")])
      .with_columns(pl.col("c").str.split(";")).explode("c"))
mem = c1.select(["date", "main_concept"]).join(
    gn.rename({"c": "main_concept"}), on="main_concept", how="inner").select(["date", "symbol", "main_concept"])
l3_pool = lu.join(mem, on=["date", "symbol"], how="inner")
if l3_pool.height:
    mx3 = l3_pool.group_by("date").agg(pl.col("consecutive_limit_ups").max().alias("mx3"))
    l3 = (l3_pool.join(mx3, on="date")
          .filter(pl.col("consecutive_limit_ups") == pl.col("mx3"))
          .with_columns(pl.lit("L3主线内最高板").alias("tag")))
else:
    l3 = l3_pool.with_columns(pl.lit("L3主线内最高板").alias("tag"))

# ---------- 对照：同板数涨停股 ----------
same = (lu.join(l1.select(["date", "symbol"]).unique(), on=["date", "symbol"], how="anti")
        .with_columns(pl.lit("CTRL同板数非龙头").alias("tag")))
allu = lu.with_columns(pl.lit("CTRL全部涨停").alias("tag"))

panel = pl.concat([l1, l2, l3, same, allu], how="diagonal_relaxed")
panel.write_parquet(OUT)
print(f"面板已存: {OUT}  {panel.height} 行")


def stat(df, lab):
    n = df.height
    if n == 0:
        return None
    return {
        "口径": lab, "n": n,
        "天数": df["date"].n_unique(),
        "次日高开%": round(df["r_gap"].mean() or 0, 2),
        "隔日收益%": round(df["r_d1"].mean() or 0, 2),
        "隔日胜率": round((df["r_d1"] > 0).mean() or 0, 3),
        "T+1连板率": round(df["next_lianban"].mean() or 0, 3),
        "一字占比": round(df["yizi"].mean() or 0, 3),
        "平均板数": round(df["consecutive_limit_ups"].mean() or 0, 2),
    }


print("\n" + "=" * 96)
print("1. 各口径隔日收益（T+1 开盘买入，T+1 收盘卖出）")
print("=" * 96)
rows = [stat(panel.filter(pl.col("tag") == t), t) for t in
        ["L1全场最高板", "L2主线龙头", "L3主线内最高板", "CTRL同板数非龙头", "CTRL全部涨停"]]
print(pl.DataFrame([r for r in rows if r]).write_csv(None))

print("\n" + "=" * 96)
print("2. 分市场环境")
print("=" * 96)
recs = []
for ph in sorted(panel["phase"].drop_nulls().unique().to_list()):
    for t in ["L1全场最高板", "L2主线龙头", "CTRL全部涨停"]:
        s = panel.filter((pl.col("phase") == ph) & (pl.col("tag") == t))
        st = stat(s, t)
        if st:
            st["环境"] = ph
            recs.append(st)
print(pl.DataFrame(recs).select(["环境", "口径", "n", "隔日收益%", "隔日胜率"]).write_csv(None))

print("\n" + "=" * 96)
print("3. L1 按板数分层（判断「高位」是加分还是风险）")
print("=" * 96)
lv = panel.filter(pl.col("tag") == "L1全场最高板")
recs = []
for b in range(1, 9):
    s = lv.filter(pl.col("consecutive_limit_ups") == b)
    st = stat(s, f"{b}板")
    if st:
        recs.append(st)
print(pl.DataFrame(recs).select(["口径", "n", "次日高开%", "隔日收益%", "隔日胜率", "T+1连板率", "一字占比"]).write_csv(None))

print("\n" + "=" * 96)
print("4. L1 可买性分层（一字板买不进，必须剔除后看剩余）")
print("=" * 96)
recs = []
for lab, cond in [("一字(买不进)", pl.col("yizi")),
                  ("非一字可买", ~pl.col("yizi")),
                  ("非一字且成交额>=1亿", (~pl.col("yizi")) & (pl.col("amt_yi") >= 1))]:
    for t in ["L1全场最高板", "L2主线龙头"]:
        st = stat(panel.filter((pl.col("tag") == t) & cond), f"{t} / {lab}")
        if st:
            recs.append(st)
print(pl.DataFrame(recs).select(["口径", "n", "隔日收益%", "隔日胜率", "T+1连板率"]).write_csv(None))

# ---------- 5. 真正的打板口径：T 日涨停价买入 → T+1 开盘卖出 ----------
# 前面第 1 节是「T+1 开盘追买」，那是接力的口径。
# 打板的钱来自隔夜高开，所以正确口径是 T 日以涨停价（收盘价）买入，T+1 开盘卖出。
print("\n" + "=" * 96)
print("5. 打板口径：T日涨停价买入 → T+1开盘卖出（收益 = r_gap）")
print("=" * 96)


def board_stat(df, lab):
    n = df.height
    if n == 0:
        return None
    g = df["r_gap"].drop_nulls()
    return {
        "口径": lab, "n": n, "天数": df["date"].n_unique(),
        "次日高开%": round(g.mean(), 2) if g.len() else None,
        "高开率": round((g > 0).mean(), 3) if g.len() else None,
        "中位数%": round(g.median(), 2) if g.len() else None,
        "亏损超5%占比": round((g < -5).mean(), 3) if g.len() else None,
    }


recs = []
for lab, cond in [("全部(含一字)", pl.lit(True)),
                  ("剔除一字(真可买)", ~pl.col("yizi")),
                  ("剔除一字+成交额>=1亿", (~pl.col("yizi")) & (pl.col("amt_yi") >= 1)),
                  ("剔除一字+成交额>=5亿", (~pl.col("yizi")) & (pl.col("amt_yi") >= 5))]:
    for t in ["L1全场最高板", "L2主线龙头", "L3主线内最高板", "CTRL同板数非龙头", "CTRL全部涨停"]:
        st = board_stat(panel.filter((pl.col("tag") == t) & cond), f"{t} / {lab}")
        if st:
            recs.append(st)
print(pl.DataFrame(recs).select(["口径", "n", "次日高开%", "高开率", "中位数%", "亏损超5%占比"]).write_csv(None))

print("\n" + "=" * 96)
print("6. 剔除一字后可买池：分市场环境 + 分板数")
print("=" * 96)
ok = panel.filter(~pl.col("yizi"))
recs = []
for ph in sorted(ok["phase"].drop_nulls().unique().to_list()):
    for t in ["L1全场最高板", "L2主线龙头", "CTRL全部涨停"]:
        st = board_stat(ok.filter((pl.col("phase") == ph) & (pl.col("tag") == t)), f"{ph}/{t}")
        if st:
            recs.append(st)
print(pl.DataFrame(recs).select(["口径", "n", "次日高开%", "高开率"]).write_csv(None))

recs = []
for b in range(1, 9):
    for t in ["L1全场最高板", "L2主线龙头", "CTRL全部涨停"]:
        st = board_stat(ok.filter((pl.col("tag") == t) & (pl.col("consecutive_limit_ups") == b)),
                        f"{t}/{b}板")
        if st:
            recs.append(st)
print("\n按板数（剔除一字后可买池）:")
print(pl.DataFrame(recs).select(["口径", "n", "次日高开%", "高开率", "中位数%"]).write_csv(None))

print("\n" + "=" * 96)
print("7. 龙头 vs 同板数非龙头：配对超额（控制板数后的净效应）")
print("=" * 96)
recs = []
for b in range(1, 9):
    a = ok.filter((pl.col("tag") == "L1全场最高板") & (pl.col("consecutive_limit_ups") == b))
    c = ok.filter((pl.col("tag") == "CTRL同板数非龙头") & (pl.col("consecutive_limit_ups") == b))
    if a.height < 10 or c.height < 10:
        continue
    recs.append({"板数": b, "龙头n": a.height,
                 "龙头高开%": round(a["r_gap"].mean(), 2),
                 "非龙头n": c.height,
                 "非龙头高开%": round(c["r_gap"].mean(), 2),
                 "超额pp": round(a["r_gap"].mean() - c["r_gap"].mean(), 2)})
print(pl.DataFrame(recs).write_csv(None))

