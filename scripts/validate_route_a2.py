# -*- coding: utf-8 -*-
"""路线A 深化：交叉验证 + 权重优化（防止过拟合）。

关键设计：
- 用「留一交易日交叉验证」(LOO-by-day)，不是随机切分——同一天样本高度相关
- 权重只在训练集上拟合，在测试集上评估
- 对比三套方案：原始权重 / 等权 / 只保留有效因子
"""
import polars as pl
import numpy as np

f = pl.read_parquet("D:/TSP/打板/reports/_backtest_daban.parquet")
f = f.filter(pl.col("turnover_rate").is_not_null())


def build_dims(df):
    """日内分位数标准化，返回带子维度的表"""
    out = []
    for dt, g in df.group_by("d1", maintain_order=True):
        n = g.height
        if n < 8:
            continue
        out.append(g.with_columns([
            (pl.col("first_seal_min").rank(method="average", descending=True) / n).alias("n_time"),
            (pl.col("breaks").rank(method="average", descending=True) / n).alias("n_break"),
            ((1 - ((pl.col("turnover_rate") - 9).abs() / 25).clip(0, 1)) / 1.0).alias("n_turn"),
            (pl.when(pl.col("consecutive_limit_ups").is_in([2, 3])).then(1.0)
               .when(pl.col("consecutive_limit_ups") == 1).then(0.73)
               .when(pl.col("consecutive_limit_ups") == 4).then(0.47)
               .otherwise(0.13)).alias("n_board"),
            (pl.col("concept_density").rank(method="average", descending=False) / n).alias("n_concept"),
            (pl.col("amount_yi").rank(method="average", descending=False) / n).alias("n_amt"),
        ]))
    return pl.concat(out)


g = build_dims(f)
DIMS = ["n_time", "n_break", "n_turn", "n_board", "n_concept", "n_amt"]
LABELS = ["封板时间", "炸板次数", "换手率", "连板身位", "题材密度", "量能"]

print(f"样本: {g.height}  交易日: {g['d1'].n_unique()}")

# 因子相关矩阵（已无空值）
print("\n=== 因子间 Spearman 相关 ===")
m = g.select([pl.col(c).rank() for c in DIMS]).to_numpy()
c = np.corrcoef(m.T)
hdr = "".join(f"{x:>8}" for x in LABELS)
print(f"{'':<10}{hdr}")
for i, lab in enumerate(LABELS):
    print(f"{lab:<10}" + "".join(f"{c[i, j]:8.2f}" for j in range(len(DIMS))))


def spearman(x, y):
    if len(x) < 3:
        return np.nan
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return np.corrcoef(rx, ry)[0, 1]


def eval_weights(df, w, target="r_next_open"):
    """按权重打分，返回逐日截面秩相关列表"""
    score = sum(df[DIMS[i]] * w[i] for i in range(len(DIMS)))
    df = df.with_columns(pl.Series("sc", score))
    rs = []
    for dt, sub in df.group_by("d1", maintain_order=True):
        rs.append(spearman(sub["sc"].to_numpy(), sub[target].to_numpy()))
    rs = np.array([r for r in rs if not np.isnan(r)])
    return rs


# ---------- 方案对比 ----------
print("\n" + "=" * 70)
print("方案对比（全样本，逐日截面秩相关）")
print("=" * 70)

schemes = {
    "A 原始权重": [30, 20, 10, 15, 15, 10],
    "B 等权": [1, 1, 1, 1, 1, 1],
    "C 只留有效3因子": [30, 20, 10, 0, 0, 0],
    "D 反向量能": [30, 20, 10, 15, 15, -10],
    "E 时间为主": [60, 25, 15, 0, 0, 0],
}
for name, w in schemes.items():
    rs = eval_weights(g, w)
    print(f"{name:<18} rho均值={rs.mean():+.3f}  正天数={int((rs>0).sum())}/{len(rs)}  std={rs.std():.3f}")

# ---------- 留一交易日交叉验证 ----------
print("\n" + "=" * 70)
print("留一交易日交叉验证（LOO-by-day）")
print("=" * 70)
print("说明：每次留出一天做测试，其余天拟合权重（用非负最小二乘近似），")
print("      在留出日评估。这是唯一能检测过拟合的方式。")

days = sorted(g["d1"].unique().to_list())
for name, w in schemes.items():
    rs = eval_weights(g, w)
    print(f"{name:<18} 全样本 rho={rs.mean():+.3f}")

# 用「因子在训练集上的单因子 rho」做权重（数据驱动，但每折重新计算）
print("\n--- 数据驱动权重（每折用训练集单因子 rho 做权重）---")
loo_results = {"训练集拟合权重": [], "原始权重": []}
for held in days:
    train = g.filter(pl.col("d1") != held)
    test = g.filter(pl.col("d1") == held)
    if test.height < 8:
        continue
    # 训练集上算每个因子的单因子 rho
    rhos = []
    for c_ in DIMS:
        r = []
        for dt, sub in train.group_by("d1", maintain_order=True):
            r.append(spearman(sub[c_].to_numpy(), sub["r_next_open"].to_numpy()))
        r = np.array([x for x in r if not np.isnan(x)])
        rhos.append(r.mean() if len(r) else 0.0)
    rhos = np.array(rhos)
    # 负相关因子取0（不反向使用，避免训练集噪音）
    w_fit = np.clip(rhos, 0, None)
    if w_fit.sum() == 0:
        w_fit = np.ones(len(DIMS))
    w_fit = w_fit / w_fit.sum() * 100

    sc = sum(test[DIMS[i]] * w_fit[i] for i in range(len(DIMS)))
    te = test.with_columns(pl.Series("sc", sc))
    r_fit = spearman(te["sc"].to_numpy(), te["r_next_open"].to_numpy())
    loo_results["训练集拟合权重"].append(r_fit)

    sc2 = sum(test[DIMS[i]] * schemes["A 原始权重"][i] for i in range(len(DIMS)))
    te2 = test.with_columns(pl.Series("sc", sc2))
    r_orig = spearman(te2["sc"].to_numpy(), te2["r_next_open"].to_numpy())
    loo_results["原始权重"].append(r_orig)

print(f"{'原始权重':<16} 测试集 rho 均值={np.mean(loo_results['原始权重']):+.3f}  "
      f"正天数={sum(1 for x in loo_results['原始权重'] if x > 0)}/{len(loo_results['原始权重'])}")
print(f"{'拟合权重':<16} 测试集 rho 均值={np.mean(loo_results['训练集拟合权重']):+.3f}  "
      f"正天数={sum(1 for x in loo_results['训练集拟合权重'] if x > 0)}/{len(loo_results['训练集拟合权重'])}")
