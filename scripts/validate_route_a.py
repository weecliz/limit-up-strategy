# -*- coding: utf-8 -*-
"""路线A：对涨停强度评分做严谨验证。

验证目标：评分与「次日高开/连板」的正相关性，是真实信号还是 11 天样本的偶然？

方法：
1. 逐日截面 Spearman 秩相关（消除市场整体涨跌的影响）
2. 留一法（LOO）：每次剔除一天，看结论是否稳定
3. 分市场环境（phase）验证
4. 单因子归因：每个维度单独的有效性
5. 置换检验（permutation test）：把评分随机打乱 1000 次，看真实相关性的显著性
"""
import polars as pl
import numpy as np

F = "D:/TSP/打板/reports/_backtest_daban.parquet"
REGIME = "D:/TSP/data/regime_history/part.parquet"

f = pl.read_parquet(F)
rg = pl.read_parquet(REGIME).select(["date", "phase", "state", "score", "limit_up", "seal_rate"])

# score 列名冲突，重命名环境分；date 转字符串对齐
rg = rg.rename({"score": "mkt_score"}).with_columns(
    pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
f = f.join(rg, left_on="d1", right_on="date", how="left")

print("=" * 70)
print("样本概览")
print("=" * 70)
print(f"样本数: {f.height}  交易日: {f['d1'].n_unique()}")
print(f"日期范围: {f['d1'].min()} ~ {f['d1'].max()}")
print(f"环境覆盖: {f.filter(pl.col('phase').is_not_null()).height} 条有 phase")
print("\n环境分布:")
print(f.group_by(["phase", "state"]).len().sort("len", descending=True).write_csv(None))


def spearman(x, y):
    """Spearman 秩相关（用 polars rank 再求 Pearson）"""
    n = len(x)
    if n < 3:
        return np.nan
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    rx = rx.astype(float)
    ry = ry.astype(float)
    return np.corrcoef(rx, ry)[0, 1]


# ---------- 1. 逐日截面秩相关 ----------
print("\n" + "=" * 70)
print("1. 逐日截面 Spearman 秩相关（评分 vs 次日开盘收益）")
print("=" * 70)

rows = []
for dt, g in f.group_by("d1", maintain_order=True):
    dt = dt[0]
    if g.height < 8:
        continue
    x = g["score"].to_numpy()
    y_open = g["r_next_open"].to_numpy()
    y_lb = g["is_lianban"].to_numpy().astype(float)
    rows.append({
        "date": dt, "n": g.height,
        "rho_open": round(spearman(x, y_open), 3),
        "rho_lianban": round(spearman(x, y_lb), 3),
        "phase": g["phase"][0], "mkt_score": g["mkt_score"][0],
        "limit_up": g["limit_up"][0],
    })

daily = pl.DataFrame(rows).sort("date")
print(daily.write_csv(None))

r_open = daily["rho_open"].to_numpy()
r_lb = daily["rho_lianban"].to_numpy()
print(f"\nrho_open: 均值={np.nanmean(r_open):+.3f}  中位数={np.nanmedian(r_open):+.3f}  "
      f"正值天数={int((r_open > 0).sum())}/{len(r_open)}")
print(f"rho_lianban: 均值={np.nanmean(r_lb):+.3f}  中位数={np.nanmedian(r_lb):+.3f}  "
      f"正值天数={int((r_lb > 0).sum())}/{len(r_lb)}")

# ---------- 2. 留一法 ----------
print("\n" + "=" * 70)
print("2. 留一法（LOO）：每次剔除一天，看均值相关是否稳健")
print("=" * 70)
loo = []
for i in range(len(r_open)):
    rest = np.delete(r_open, i)
    loo.append(np.nanmean(rest))
loo = np.array(loo)
print(f"全样本均值: {np.nanmean(r_open):+.3f}")
print(f"LOO 均值范围: [{loo.min():+.3f}, {loo.max():+.3f}]")
print(f"LOO 全部为正: {bool((loo > 0).all())}")
print(f"说明: 若范围窄且全正，结论不依赖任何单日")

# 剔除贡献最大的那天再看
biggest = f.group_by("d1").len().sort("len", descending=True).row(0, named=True)
print(f"\n最大单日样本: {biggest['d1']} 共 {biggest['len']} 条 "
      f"({biggest['len']/f.height*100:.1f}%)")

# ---------- 3. 分环境 ----------
print("\n" + "=" * 70)
print("3. 分市场环境验证")
print("=" * 70)
print(daily.filter(pl.col("phase").is_not_null())
      .group_by("phase").agg([
          pl.len().alias("天数"),
          pl.col("rho_open").mean().round(3).alias("rho_open均值"),
          pl.col("rho_open").median().round(3).alias("rho_open中位"),
          pl.col("limit_up").mean().round(0).alias("平均涨停数"),
      ]).sort("天数", descending=True).write_csv(None))

# 按市场强度分组
print("\n按当日涨停数分组（市场强弱代理）:")
daily2 = daily.with_columns(
    pl.when(pl.col("limit_up") < 50).then(pl.lit("弱(<50)"))
    .when(pl.col("limit_up") < 150).then(pl.lit("中(50-150)"))
    .otherwise(pl.lit("强(>150)")).alias("mkt"))
print(daily2.group_by("mkt").agg([
    pl.len().alias("天数"),
    pl.col("rho_open").mean().round(3).alias("rho_open均值"),
    pl.col("rho_lianban").mean().round(3).alias("rho_连板均值"),
]).sort("mkt").write_csv(None))

# ---------- 4. 单因子归因 ----------
print("\n" + "=" * 70)
print("4. 单因子归因：逐日截面秩相关（每个维度单独）")
print("=" * 70)
# 子维度分未落盘，按同一口径在日内重算（分位数标准化）
def add_dims(df):
    out = []
    for dt, g in df.group_by("d1", maintain_order=True):
        n = g.height
        if n < 8:
            continue
        g = g.with_columns([
            (pl.col("first_seal_min").rank(method="average", descending=True) / n * 30).alias("s_time"),
            (pl.col("breaks").rank(method="average", descending=True) / n * 20).alias("s_break"),
            ((1 - ((pl.col("turnover_rate") - 9).abs() / 25).clip(0, 1)) * 10).alias("s_turn"),
            (pl.when(pl.col("consecutive_limit_ups").is_in([2, 3])).then(15.0)
               .when(pl.col("consecutive_limit_ups") == 1).then(11.0)
               .when(pl.col("consecutive_limit_ups") == 4).then(7.0)
               .otherwise(2.0)).alias("s_board"),
            (pl.col("concept_density").rank(method="average", descending=False) / n * 15).alias("s_concept"),
            (pl.col("amount_yi").rank(method="average", descending=False) / n * 10).alias("s_amt"),
        ])
        out.append(g)
    return pl.concat(out)

f = add_dims(f)

factors = {
    "s_time": "封板时间", "s_break": "炸板次数", "s_turn": "换手率",
    "s_board": "连板身位", "s_concept": "题材密度", "s_amt": "量能",
}
att = []
for col, label in factors.items():
    rhos = []
    for dt, g in f.group_by("d1", maintain_order=True):
        if g.height < 8:
            continue
        rhos.append(spearman(g[col].to_numpy(), g["r_next_open"].to_numpy()))
    rhos = np.array([r for r in rhos if not np.isnan(r)])
    att.append({
        "维度": label, "col": col,
        "rho均值": round(float(np.nanmean(rhos)), 3),
        "正天数": f"{int((rhos>0).sum())}/{len(rhos)}",
        "std": round(float(np.nanstd(rhos)), 3),
    })
print(pl.DataFrame(att).sort("rho均值", descending=True).write_csv(None))

# ---------- 5. 置换检验 ----------
print("\n" + "=" * 70)
print("5. 置换检验（1000次随机打乱评分）")
print("=" * 70)
rng = np.random.default_rng(42)
obs = np.nanmean(r_open)
null = []
# 逐日打乱 score 再重算，保持日间结构
day_groups = [(dt, g) for dt, g in f.group_by("d1", maintain_order=True) if g.height >= 8]
for _ in range(1000):
    rs = []
    for dt, g in day_groups:
        x = g["score"].to_numpy().copy()
        rng.shuffle(x)
        rs.append(spearman(x, g["r_next_open"].to_numpy()))
    null.append(np.nanmean(rs))
null = np.array(null)
p = (np.abs(null) >= abs(obs)).mean()
print(f"观测值: {obs:+.3f}")
print(f"零分布: 均值={null.mean():+.3f}  std={null.std():.3f}  95%区间=[{np.percentile(null,2.5):+.3f}, {np.percentile(null,97.5):+.3f}]")
print(f"p 值: {p:.4f}")
print(f"结论: {'显著（p<0.05）' if p < 0.05 else '不显著（无法排除偶然）'}")

# ---------- 6. 样本量警告 ----------
print("\n" + "=" * 70)
print("6. 统计功效说明")
print("=" * 70)
n_days = len(r_open)
print(f"有效交易日: {n_days}")
print(f"要检出 rho≈0.3 的效应（80%功效, α=0.05），约需 {int((2.8/0.3)**2)+3} 个交易日")
print(f"当前样本{'足够' if n_days >= 90 else '不足'}（{n_days} vs 需要约 90）")
