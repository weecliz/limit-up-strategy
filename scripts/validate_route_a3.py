# -*- coding: utf-8 -*-
"""路线A 深化2：因子稳定性 + 标准化方法对比 + 分层收益。

回答三个问题：
1. 哪些因子在不同日子都稳定有效？（用逐日符号一致性）
2. 分位数标准化 vs z-score vs min-max，哪个区分度更好？
3. 最终评分分组的实际收益差是多少？
"""
import polars as pl
import numpy as np

f = pl.read_parquet("D:/TSP/打板/reports/_backtest_daban.parquet")
f = f.filter(pl.col("turnover_rate").is_not_null())
DIMS_RAW = ["first_seal_min", "breaks", "turnover_rate", "consecutive_limit_ups",
            "concept_density", "amount_yi"]
LABELS = ["封板时间", "炸板次数", "换手率", "连板身位", "题材密度", "量能"]

print(f"样本: {f.height}  交易日: {f['d1'].n_unique()}")


def spearman(x, y):
    if len(x) < 3:
        return np.nan
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return np.corrcoef(rx, ry)[0, 1]


# ========== 1. 逐日单因子 rho 稳定性 ==========
print("\n" + "=" * 70)
print("1. 逐日单因子秩相关（看方向稳定性）")
print("=" * 70)

# 方向的期望：封板时间、炸板、换手(9%附近)、量能 -> 无法直接定义，用「正向化」后再测
def norm_quantile(df):
    out = []
    for dt, g in df.group_by("d1", maintain_order=True):
        n = g.height
        if n < 8:
            continue
        out.append(g.with_columns([
            (pl.col("first_seal_min").rank(descending=True) / n).alias("q_time"),
            (pl.col("breaks").rank(descending=True) / n).alias("q_break"),
            ((1 - ((pl.col("turnover_rate") - 9).abs() / 25).clip(0, 1))).alias("q_turn"),
            (pl.when(pl.col("consecutive_limit_ups").is_in([2, 3])).then(1.0)
               .when(pl.col("consecutive_limit_ups") == 1).then(0.73)
               .when(pl.col("consecutive_limit_ups") == 4).then(0.47)
               .otherwise(0.13)).alias("q_board"),
            (pl.col("concept_density").rank(descending=False) / n).alias("q_concept"),
            (pl.col("amount_yi").rank(descending=False) / n).alias("q_amt"),
        ]))
    return pl.concat(out)


g = norm_quantile(f)
QDIMS = ["q_time", "q_break", "q_turn", "q_board", "q_concept", "q_amt"]

print(f"{'因子':<10}{'rho均值':>10}{'正天数':>10}{'std':>8}{'最小':>8}{'最大':>8}  判定")
print("-" * 70)
factor_stat = {}
for c_, lab in zip(QDIMS, LABELS):
    rs = []
    for dt, sub in g.group_by("d1", maintain_order=True):
        rs.append(spearman(sub[c_].to_numpy(), sub["r_next_open"].to_numpy()))
    rs = np.array([r for r in rs if not np.isnan(r)])
    pos = int((rs > 0).sum())
    verdict = "稳定有效" if pos >= 9 else ("弱有效" if pos >= 7 else "无效/反向")
    factor_stat[c_] = (rs.mean(), pos, len(rs))
    print(f"{lab:<10}{rs.mean():>+10.3f}{pos:>7}/{len(rs):<3}{rs.std():>8.3f}"
          f"{rs.min():>8.3f}{rs.max():>8.3f}  {verdict}")

# ========== 2. 标准化方法对比 ==========
print("\n" + "=" * 70)
print("2. 标准化方法对比（区分度：唯一值个数 / 分数标准差）")
print("=" * 70)


def build(df, method):
    out = []
    for dt, gg in df.group_by("d1", maintain_order=True):
        n = gg.height
        if n < 8:
            continue
        if method == "quantile":
            out.append(gg.with_columns([
                (pl.col("first_seal_min").rank(descending=True) / n).alias("z_time"),
                (pl.col("breaks").rank(descending=True) / n).alias("z_break"),
                ((1 - ((pl.col("turnover_rate") - 9).abs() / 25).clip(0, 1))).alias("z_turn"),
                (pl.when(pl.col("consecutive_limit_ups").is_in([2, 3])).then(1.0)
                   .when(pl.col("consecutive_limit_ups") == 1).then(0.73)
                   .when(pl.col("consecutive_limit_ups") == 4).then(0.47)
                   .otherwise(0.13)).alias("z_board"),
                (pl.col("concept_density").rank(descending=False) / n).alias("z_concept"),
                (pl.col("amount_yi").rank(descending=False) / n).alias("z_amt"),
            ]))
        elif method == "minmax":
            out.append(gg.with_columns([
                ((pl.col("first_seal_min").max() - pl.col("first_seal_min")) /
                 (pl.col("first_seal_min").max() - pl.col("first_seal_min").min() + 1e-9)).alias("z_time"),
                ((pl.col("breaks").max() - pl.col("breaks")) /
                 (pl.col("breaks").max() - pl.col("breaks").min() + 1e-9)).alias("z_break"),
                ((1 - ((pl.col("turnover_rate") - 9).abs() / 25).clip(0, 1))).alias("z_turn"),
                (pl.when(pl.col("consecutive_limit_ups").is_in([2, 3])).then(1.0)
                   .when(pl.col("consecutive_limit_ups") == 1).then(0.73)
                   .when(pl.col("consecutive_limit_ups") == 4).then(0.47)
                   .otherwise(0.13)).alias("z_board"),
                ((pl.col("concept_density") - pl.col("concept_density").min()) /
                 (pl.col("concept_density").max() - pl.col("concept_density").min() + 1e-9)).alias("z_concept"),
                ((pl.col("amount_yi") - pl.col("amount_yi").min()) /
                 (pl.col("amount_yi").max() - pl.col("amount_yi").min() + 1e-9)).alias("z_amt"),
            ]))
    return pl.concat(out)


ZDIMS = ["z_time", "z_break", "z_turn", "z_board", "z_concept", "z_amt"]
# 只用有效3因子：时间60 炸板25 换手15
W_BEST = {"z_time": 60, "z_break": 25, "z_turn": 15, "z_board": 0, "z_concept": 0, "z_amt": 0}

for method in ["quantile", "minmax"]:
    d = build(f, method)
    score = sum(d[ZDIMS[i]] * W_BEST[ZDIMS[i]] for i in range(len(ZDIMS)))
    d = d.with_columns(pl.Series("sc", score))
    rs = []
    for dt, sub in d.group_by("d1", maintain_order=True):
        rs.append(spearman(sub["sc"].to_numpy(), sub["r_next_open"].to_numpy()))
    rs = np.array([r for r in rs if not np.isnan(r)])
    print(f"{method:<10} 唯一分数值={d['sc'].n_unique():>5}  std={d['sc'].std():.2f}  "
          f"rho均值={rs.mean():+.3f}  正天数={int((rs>0).sum())}/{len(rs)}")

# ========== 3. 分层收益 ==========
print("\n" + "=" * 70)
print("3. 最终评分分层收益（quantile标准化 + 只留3有效因子）")
print("=" * 70)
d = build(f, "quantile")
score = sum(d[ZDIMS[i]] * W_BEST[ZDIMS[i]] for i in range(len(ZDIMS)))
d = d.with_columns(pl.Series("sc", score))
d = d.with_columns((pl.col("sc").rank(descending=True).over("d1") /
                    pl.len().over("d1")).alias("pct"))
d = d.with_columns(
    pl.when(pl.col("pct") <= 0.2).then(pl.lit("TOP20%"))
    .when(pl.col("pct") <= 0.4).then(pl.lit("20-40%"))
    .when(pl.col("pct") <= 0.6).then(pl.lit("40-60%"))
    .when(pl.col("pct") <= 0.8).then(pl.lit("60-80%"))
    .otherwise(pl.lit("BOT20%")).alias("grp"))

print(d.group_by("grp").agg([
    pl.len().alias("n"),
    pl.col("r_next_open").mean().round(2).alias("次日开盘卖"),
    pl.col("r_next_close").mean().round(2).alias("次日收盘卖"),
    (pl.col("r_next_open") > 0).mean().round(3).alias("高开率"),
    pl.col("is_lianban").mean().round(3).alias("连板率"),
    (pl.col("r_next_open") < -3).mean().round(3).alias("低开3%+率"),
]).sort("grp", descending=True).write_csv(None))

d.write_parquet("D:/TSP/打板/reports/_optimized_v2.parquet")
print("\n已保存: reports/_optimized_v2.parquet")
