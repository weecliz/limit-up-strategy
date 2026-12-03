# -*- coding: utf-8 -*-
"""换手率/量能方向修正 + 维度去重后的验证。

修正两个 bug：
  BUG1: 换手率原用「9% 最优」倒 V 形，实际是单调反向（低换手更好）
  BUG2: 成交额 = 换手率 × 流通市值，两者同源，不应重复计入

验证内容：
  1. 修正方向后各因子真实 rho
  2. 换手率与成交额是否应合并
  3. 线性 vs 非线性（倒V）哪个更优
  4. 修正后总评分 rho 与分层收益
"""
import polars as pl
import numpy as np

f = pl.read_parquet("D:/TSP/打板/reports/_backtest_daban.parquet")
f = f.filter(pl.col("turnover_rate").is_not_null())
inst = pl.read_parquet("D:/TSP/data/instruments/instruments.parquet").select(
    ["symbol", "float_shares"])
f = f.join(inst, on="symbol", how="left").with_columns(
    (pl.col("float_shares") * pl.col("buy_price") / 1e8).alias("float_cap"))

print(f"样本: {f.height}  交易日: {f['d1'].n_unique()}")


def sp(x, y):
    if len(x) < 3:
        return np.nan
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return np.corrcoef(rx, ry)[0, 1]


def daily_rho(df, col, target="r_next_open"):
    rs = [sp(g[col].to_numpy(), g[target].to_numpy())
          for _, g in df.group_by("d1", maintain_order=True) if g.height >= 8]
    rs = np.array([r for r in rs if not np.isnan(r)])
    return rs.mean(), int((rs > 0).sum()), len(rs)


# ========== 1. 修正方向后的真实 rho ==========
print("\n" + "=" * 70)
print("1. 原始因子方向（单调，不做任何形状假设）")
print("=" * 70)
print(f"{'因子':<14}{'rho':>9}{'正天数':>10}{'方向解读'}")
print("-" * 62)
# 注意：rho 为负 = 该指标数值越小，次日表现越好
factors = [
    ("first_seal_min", "封板时间", "负=越早封越好"),
    ("breaks", "炸板次数", "负=越少炸越好"),
    ("turnover_rate", "换手率", "负=换手越低越好"),
    ("amount_yi", "成交额", "负=成交额越小越好"),
    ("float_cap", "流通市值", "近0=无效"),
    ("concept_density", "题材密度", "近0=无效"),
    ("consecutive_limit_ups", "连板数", "近0=无效"),
]
for col, lab, expect in factors:
    m, pos, n = daily_rho(f, col)
    print(f"{lab:<14}{m:>+9.3f}{pos:>7}/{n:<3}{expect}")

# ========== 2. 换手率与成交额的关系 ==========
print("\n" + "=" * 70)
print("2. 换手率 vs 成交额：是否同源？")
print("=" * 70)
print(f"数学关系: amount = turnover_rate × 流通市值")
r = f.select(pl.corr("turnover_rate", "amount_yi", method="spearman")).item()
print(f"实测 Spearman: {r:+.3f}")
print(f"换手率 rho:  {daily_rho(f, 'turnover_rate')[0]:+.3f}")
print(f"成交额 rho:  {daily_rho(f, 'amount_yi')[0]:+.3f}")
print("判定: 同源（低换手 = 低成交额 = 筹码未松动），取换手率即可，")
print("      它不受市值影响，是更纯的「筹码松动度」度量。")

# ========== 3. 换手率：线性 vs 倒V ==========
print("\n" + "=" * 70)
print("3. 换手率函数形状对比")
print("=" * 70)


def build(df):
    out = []
    for dt, g in df.group_by("d1", maintain_order=True):
        n = g.height
        if n < 8:
            continue
        out.append(g.with_columns([
            (pl.col("first_seal_min").rank(descending=True) / n).alias("q_time"),
            (pl.col("breaks").rank(descending=True) / n).alias("q_break"),
            # 修正：单调反向
            (pl.col("turnover_rate").rank(descending=True) / n).alias("q_turn_lin"),
            # 原版：倒V（9%最优）
            ((1 - ((pl.col("turnover_rate") - 9).abs() / 25).clip(0, 1))).alias("q_turn_inv"),
            (pl.col("amount_yi").rank(descending=True) / n).alias("q_amt_inv"),
            (pl.col("concept_density").rank(descending=False) / n).alias("q_concept"),
        ]))
    return pl.concat(out)


g = build(f)
for col, lab in [("q_turn_lin", "线性(低换手→高分)"), ("q_turn_inv", "倒V(9%最优)")]:
    m, pos, n = daily_rho(g, col)
    print(f"{lab:<22} rho={m:+.3f}  正天数={pos}/{n}")

# ========== 4. 修正后总评分 ==========
print("\n" + "=" * 70)
print("4. 修正后评分方案对比")
print("=" * 70)
schemes = {
    "v1 原始（含bug）": {"q_time": 30, "q_break": 20, "q_turn_inv": 10, "q_amt_inv": 10,
                     "q_board": 15, "q_concept": 15},
    "v2 有bug版": {"q_time": 60, "q_break": 25, "q_turn_inv": 15},
    "v3 修正方向": {"q_time": 55, "q_break": 25, "q_turn_lin": 20},
    "v3b 加题材": {"q_time": 50, "q_break": 22, "q_turn_lin": 18, "q_concept": 10},
    "v3c 全有效因子": {"q_time": 50, "q_break": 20, "q_turn_lin": 18, "q_concept": 12},
}

# 补 q_board（v1 用）
out = []
for dt, gg in f.group_by("d1", maintain_order=True):
    n = gg.height
    if n < 8:
        continue
    out.append(gg.with_columns([
        (pl.when(pl.col("consecutive_limit_ups").is_in([2, 3])).then(1.0)
           .when(pl.col("consecutive_limit_ups") == 1).then(0.73)
           .when(pl.col("consecutive_limit_ups") == 4).then(0.47)
           .otherwise(0.13)).alias("q_board"),
    ]))
g = g.join(pl.concat(out).select(["symbol", "d1", "q_board"]), on=["symbol", "d1"], how="left")

for name, w in schemes.items():
    sc = sum(g[k] * v for k, v in w.items() if k in g.columns)
    d = g.with_columns(pl.Series("sc", sc))
    m, pos, n = daily_rho(d, "sc")
    # 分层
    d = d.with_columns((pl.col("sc").rank(descending=True).over("d1") /
                        pl.len().over("d1")).alias("pct"))
    top = d.filter(pl.col("pct") <= 0.2)["r_next_open"].mean()
    bot = d.filter(pl.col("pct") > 0.8)["r_next_open"].mean()
    print(f"{name:<18} rho={m:+.3f}  正={pos}/{n}  TOP20%={top:+.2f}%  BOT20%={bot:+.2f}%  差={top-bot:+.2f}pp")

# ========== 5. 样本外检验（修正版）==========
print("\n" + "=" * 70)
print("5. 时间外推检验（修正版，前N天训练→后M天测试）")
print("=" * 70)
days = sorted(g["d1"].unique().to_list())
QD = ["q_time", "q_break", "q_turn_lin", "q_concept", "q_amt_inv"]


def fit_w(train, pool):
    rhos = []
    for c_ in pool:
        rs = [sp(s[c_].to_numpy(), s["r_next_open"].to_numpy())
              for _, s in train.group_by("d1", maintain_order=True) if s.height >= 8]
        rs = np.array([r for r in rs if not np.isnan(r)])
        rhos.append(float(rs.mean()) if rs.size else 0.0)
    w = np.clip(np.array(rhos), 0, None)
    return w / w.sum() * 100 if w.sum() > 0 else np.ones(len(pool)) / len(pool) * 100


for split in [5, 6, 7]:
    tr = g.filter(pl.col("d1").is_in(days[:split]))
    te = g.filter(pl.col("d1").is_in(days[split:]))
    if te["d1"].n_unique() < 2:
        continue
    w = fit_w(tr, QD)
    sc_tr = sum(tr[QD[i]] * w[i] for i in range(len(QD)))
    sc_te = sum(te[QD[i]] * w[i] for i in range(len(QD)))
    m_tr, _, _ = daily_rho(tr.with_columns(pl.Series("sc", sc_tr)), "sc")
    m_te, pos_te, n_te = daily_rho(te.with_columns(pl.Series("sc", sc_te)), "sc")
    print(f"前{split}/后{len(days)-split}天: 训练={m_tr:+.3f} 测试={m_te:+.3f} 测试正={pos_te}/{n_te}")
    print("  权重: " + "  ".join(f"{QD[i][2:]}={w[i]:.0f}" for i in range(len(QD)) if w[i] > 0.5))
