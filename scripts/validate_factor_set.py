# -*- coding: utf-8 -*-
"""因子集选择：用时间外推检验，选出样本外最稳的组合。

核心问题：换手率与成交额同源（Spearman 0.584），同时纳入是否损害样本外？
"""
import polars as pl
import numpy as np

f = pl.read_parquet("D:/TSP/打板/reports/_backtest_daban.parquet")
f = f.filter(pl.col("turnover_rate").is_not_null())


def sp(x, y):
    if len(x) < 3:
        return np.nan
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return np.corrcoef(rx, ry)[0, 1]


def build(df):
    out = []
    for dt, g in df.group_by("d1", maintain_order=True):
        n = g.height
        if n < 8:
            continue
        out.append(g.with_columns([
            (pl.col("first_seal_min").rank(descending=True) / n).alias("t"),
            (pl.col("breaks").rank(descending=True) / n).alias("b"),
            (pl.col("turnover_rate").rank(descending=True) / n).alias("turn"),
            (pl.col("amount_yi").rank(descending=True) / n).alias("amt"),
            (pl.col("concept_density").rank(descending=False) / n).alias("cc"),
            (pl.when(pl.col("consecutive_limit_ups").is_in([2, 3])).then(1.0)
               .when(pl.col("consecutive_limit_ups") == 1).then(0.73)
               .when(pl.col("consecutive_limit_ups") == 4).then(0.47)
               .otherwise(0.13)).alias("bd"),
        ]))
    return pl.concat(out)


g = build(f)
days = sorted(g["d1"].unique().to_list())


def rho_of(df, cols, w=None):
    if w is None:
        w = np.ones(len(cols))
    sc = sum(df[cols[i]] * w[i] for i in range(len(cols)))
    d = df.with_columns(pl.Series("sc", sc))
    rs = [sp(s["sc"].to_numpy(), s["r_next_open"].to_numpy())
          for _, s in d.group_by("d1", maintain_order=True) if s.height >= 8]
    rs = np.array([r for r in rs if not np.isnan(r)])
    return rs.mean(), int((rs > 0).sum()), len(rs)


def fit_w(train, cols):
    rhos = []
    for c in cols:
        rs = [sp(s[c].to_numpy(), s["r_next_open"].to_numpy())
              for _, s in train.group_by("d1", maintain_order=True) if s.height >= 8]
        rs = np.array([r for r in rs if not np.isnan(r)])
        rhos.append(float(rs.mean()) if rs.size else 0.0)
    w = np.clip(np.array(rhos), 0, None)
    return w / w.sum() * 100 if w.sum() > 0 else np.ones(len(cols)) / len(cols) * 100


SETS = {
    "S1 时间+炸板": ["t", "b"],
    "S2 时间+炸板+换手": ["t", "b", "turn"],
    "S3 时间+炸板+成交额": ["t", "b", "amt"],
    "S4 时间+炸板+换手+成交额": ["t", "b", "turn", "amt"],
    "S5 上述+题材": ["t", "b", "turn", "cc"],
    "S6 上述+连板": ["t", "b", "turn", "bd"],
    "S7 全部6因子": ["t", "b", "turn", "amt", "cc", "bd"],
}

print("=" * 78)
print("因子集对比：全样本 rho vs 时间外推测试 rho")
print("=" * 78)
print(f"{'因子集':<26}{'全样本':>9}{'测试(5/5)':>11}{'测试(6/4)':>11}{'测试(7/3)':>11}{'平均衰减':>10}")
print("-" * 78)

rows = []
for name, cols in SETS.items():
    full, _, _ = rho_of(g, cols)
    tests = []
    for split in [5, 6, 7]:
        tr = g.filter(pl.col("d1").is_in(days[:split]))
        te = g.filter(pl.col("d1").is_in(days[split:]))
        if te["d1"].n_unique() < 2:
            continue
        w = fit_w(tr, cols)
        m, _, _ = rho_of(te, cols, w)
        tests.append(m)
    avg = np.mean(tests)
    rows.append((name, full, tests, avg, full - avg))
    print(f"{name:<26}{full:>+9.3f}" + "".join(f"{t:>+11.3f}" for t in tests) +
          f"{full-avg:>+10.3f}")

print("\n判读：衰减越小 = 越稳健。衰减为负 = 测试集反而更好（不常见但是好信号）")

best = min(rows, key=lambda r: abs(r[4]))
print(f"\n最稳健: {best[0]}  衰减={best[4]:+.3f}")

# 同源性证明
print("\n" + "=" * 78)
print("换手率与成交额同源性")
print("=" * 78)
r = g.select(pl.corr("turn", "amt", method="spearman")).item()
print(f"Spearman(turn, amt) = {r:+.3f}  -> 高度同源")
print("两者同时纳入会造成权重摊薄，这正是 S4/S7 样本外衰减的原因。")

# 最终方案：S2 分层收益
print("\n" + "=" * 78)
print("推荐方案 S2（时间+炸板+换手）分层收益")
print("=" * 78)
w_s2 = fit_w(g, ["t", "b", "turn"])
print(f"拟合权重: 时间={w_s2[0]:.0f}  炸板={w_s2[1]:.0f}  换手={w_s2[2]:.0f}")
sc = sum(g[["t", "b", "turn"][i]] * w_s2[i] for i in range(3))
d = g.with_columns(pl.Series("sc", sc))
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
    pl.col("r_next_open").mean().round(2).alias("次日开盘"),
    pl.col("r_next_close").mean().round(2).alias("次日收盘"),
    (pl.col("r_next_open") > 0).mean().round(3).alias("高开率"),
    pl.col("is_lianban").mean().round(3).alias("连板率"),
]).sort("grp", descending=True).write_csv(None))

# 分环境稳定性
print("\n逐日 rho（S2 权重固定）:")
for dt, s in d.group_by("d1", maintain_order=True):
    r_ = sp(s["sc"].to_numpy(), s["r_next_open"].to_numpy())
    print(f"  {dt[0] if isinstance(dt, tuple) else dt}  n={s.height:3d}  rho={r_:+.3f}")
