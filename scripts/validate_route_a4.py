# -*- coding: utf-8 -*-
"""路线A 深化3：过拟合风险检验。

关键问题：+0.44 的 rho 是不是因为我看着全部 10 天数据调的权重？

方法：
1. 前 N 天训练 → 后 M 天测试（时间外推，真正样本外）
2. 权重敏感性分析：在最优权重附近扰动，看是否稳健
3. 与「随机权重」分布对比：优化到底带来多少超额
"""
import polars as pl
import numpy as np

f = pl.read_parquet("D:/TSP/打板/reports/_backtest_daban.parquet")
f = f.filter(pl.col("turnover_rate").is_not_null())
QDIMS = ["q_time", "q_break", "q_turn", "q_board", "q_concept", "q_amt"]
LABELS = ["封板时间", "炸板次数", "换手率", "连板身位", "题材密度", "量能"]


def build(df):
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


def spearman(x, y):
    if len(x) < 3:
        return np.nan
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return np.corrcoef(rx, ry)[0, 1]


def rho_of(df, w):
    sc = sum(df[QDIMS[i]] * w[i] for i in range(len(QDIMS)))
    d = df.with_columns(pl.Series("sc", sc))
    rs = [spearman(s["sc"].to_numpy(), s["r_next_open"].to_numpy())
          for _, s in d.group_by("d1", maintain_order=True)]
    rs = np.array([r for r in rs if not np.isnan(r)])
    return rs.mean(), rs


g = build(f)
days = sorted(g["d1"].unique().to_list())
W_OPT = [60, 25, 15, 0, 0, 0]

print(f"样本: {g.height} 天: {len(days)}")

# ---------- 1. 时间外推：前 N 天训练，后 M 天测试 ----------
print("\n" + "=" * 70)
print("1. 时间外推测试（真正样本外）")
print("=" * 70)

# 用训练集的单因子 rho 决定权重（不看测试集）
def fit_weights(train):
    rhos = []
    for c_ in QDIMS:
        rs = [spearman(s[c_].to_numpy(), s["r_next_open"].to_numpy())
              for _, s in train.group_by("d1", maintain_order=True)]
        rs = np.array([r for r in rs if not np.isnan(r)])
        rhos.append(rs.mean() if len(rs) else 0.0)
    w = np.clip(np.array(rhos), 0, None)   # 只用正向因子
    return w / w.sum() * 100 if w.sum() > 0 else np.ones(6) / 6 * 100


for split in [5, 6, 7]:
    train = g.filter(pl.col("d1").is_in(days[:split]))
    test = g.filter(pl.col("d1").is_in(days[split:]))
    if test["d1"].n_unique() < 2:
        continue
    w = fit_weights(train)
    r_tr, _ = rho_of(train, w)
    r_te, rs_te = rho_of(test, w)
    print(f"训练前{split}天/测试后{len(days)-split}天  "
          f"训练rho={r_tr:+.3f}  测试rho={r_te:+.3f}  "
          f"测试正天数={int((rs_te>0).sum())}/{len(rs_te)}")
    print(f"  拟合权重: " + "  ".join(f"{LABELS[i]}={w[i]:.0f}" for i in range(6) if w[i] > 0))

# ---------- 2. 权重敏感性 ----------
print("\n" + "=" * 70)
print("2. 权重敏感性分析（在最优权重附近扰动）")
print("=" * 70)
base = np.array([60, 25, 15, 0, 0, 0], dtype=float)
results = []
for dt_ in [0.6, 0.8, 1.0, 1.2, 1.4]:
    for db in [0.6, 0.8, 1.0, 1.2, 1.4]:
        w = base.copy()
        w[0] *= dt_
        w[1] *= db
        w[2] = 100 - w[0] - w[1]
        if w[2] <= 0:
            continue
        r, _ = rho_of(g, w)
        results.append((dt_, db, round(r, 3)))
res = pl.DataFrame(results, schema=["时间倍数", "炸板倍数", "rho"], orient="row")
print(f"rho 范围: [{res['rho'].min():.3f}, {res['rho'].max():.3f}]  "
      f"均值={res['rho'].mean():.3f}  std={res['rho'].std():.3f}")
print(f"说明: 范围窄 = 权重不敏感 = 结论稳健")

# ---------- 3. 随机权重基线 ----------
print("\n" + "=" * 70)
print("3. 随机权重分布（1000次）vs 优化权重")
print("=" * 70)
rng = np.random.default_rng(7)
rand_rhos = []
for _ in range(1000):
    w = rng.dirichlet(np.ones(6)) * 100
    r, _ = rho_of(g, w)
    rand_rhos.append(r)
rand_rhos = np.array(rand_rhos)
opt_rho, _ = rho_of(g, W_OPT)
print(f"随机权重: 均值={rand_rhos.mean():+.3f}  std={rand_rhos.std():.3f}  "
      f"95%区间=[{np.percentile(rand_rhos,2.5):+.3f}, {np.percentile(rand_rhos,97.5):+.3f}]")
print(f"优化权重: {opt_rho:+.3f}")
print(f"百分位: 优于 {(rand_rhos < opt_rho).mean()*100:.1f}% 的随机权重")

# ---------- 4. 样本量诚实说明 ----------
print("\n" + "=" * 70)
print("4. 结论可靠性")
print("=" * 70)
print(f"有效交易日: {len(days)}")
print(f"要检出 rho=0.44 (80%功效, α=0.05): 需要约 {int((2.8/0.44)**2)+3} 个交易日")
print(f"当前 {len(days)} 天 = 需要的 {len(days)/((2.8/0.44)**2+3)*100:.0f}%")
print("判定: 样本量不足，结论是「强初步证据」而非「已验证规律」")
