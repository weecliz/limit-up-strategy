# -*- coding: utf-8 -*-
"""龙头战法 · 第二步验证：时间稳定性 + 组合层面回测。

第一步（validate_leader.py）已确认：
  - 打板的收益全在隔夜高开（T日涨停买 → T+1开盘卖），不是次日追买
  - 全场最高板(L1)的一字占比 42%，剔除一字后高开从 4.44% 腰斩到 2.33%
  - 主线龙头(L2)剔除一字后 2.85%，全场涨停 1.78%，超额 +1.07pp
  - 但按同板数配对后，超额只剩 0.2~0.9pp —— 大部分「龙头」效应其实是「板数」效应
  - 超额集中在 repair 期（+1.41pp），rally 期完全没有，ebb 期反向

本步要回答：
  1. 这个超额在时间上稳定吗？（逐年 / 时间外推）
  2. 组合层面（每天买几只、等权、复利）能不能挣钱？
  3. 环境门控能不能改善？

口径：T日以涨停收盘价买入（打板），T+1开盘卖出。
      未能封住 = 不买（第一步已限定 consecutive_limit_ups>=1）。
"""
import polars as pl
import numpy as np

PANEL = "D:/TSP/打板/reports/_leader_panel.parquet"
p = pl.read_parquet(PANEL)
print(f"面板: {p.height} 行")

# ---------- 逐年稳定性 ----------
print("\n" + "=" * 100)
print("1. 逐年稳定性（剔除一字，打板口径 T日买 → T+1开盘卖）")
print("=" * 100)
ok = p.filter(~pl.col("yizi")).with_columns(
    pl.col("date").str.slice(0, 4).alias("yr"))

recs = []
for yr in sorted(ok["yr"].unique().to_list()):
    for t in ["L2主线龙头", "L3主线内最高板", "L1全场最高板", "CTRL全部涨停"]:
        s = ok.filter((pl.col("yr") == yr) & (pl.col("tag") == t))
        if s.height < 8:
            continue
        g = s["r_gap"].drop_nulls()
        recs.append({"年份": int(yr), "口径": t, "n": s.height,
                     "次日高开%": round(g.mean(), 2),
                     "高开率": round((g > 0).mean(), 3),
                     "中位数%": round(g.median(), 2)})
print(pl.DataFrame(recs).write_csv(None))

# ---------- 时间外推 ----------
print("\n" + "=" * 100)
print("2. 时间外推：前段定规则，后段只看结果")
print("=" * 100)
SPLIT = "2023-01-01"
conds = {
    "L2 全部板数": (pl.col("tag") == "L2主线龙头"),
    "L2 板数2-5": (pl.col("tag") == "L2主线龙头") & pl.col("consecutive_limit_ups").is_between(2, 5),
    "L2 板数2-5 且 成交额>=1亿": (pl.col("tag") == "L2主线龙头")
                                & pl.col("consecutive_limit_ups").is_between(2, 5)
                                & (pl.col("amt_yi") >= 1),
    "L2 板数2-5 且 repair/rally": (pl.col("tag") == "L2主线龙头")
                                  & pl.col("consecutive_limit_ups").is_between(2, 5)
                                  & pl.col("phase").is_in(["repair", "rally"]),
    "基准 全部涨停": pl.lit(True),
}
recs = []
for lab, c in conds.items():
    for seg, nm in [(pl.col("date") < SPLIT, "训练<2023"),
                    (pl.col("date") >= SPLIT, "测试>=2023")]:
        s = ok.filter(c & seg)
        if s.height < 10:
            continue
        g = s["r_gap"].drop_nulls()
        recs.append({"规则": lab, "区间": nm, "n": s.height, "天数": s["date"].n_unique(),
                     "次日高开%": round(g.mean(), 2), "高开率": round((g > 0).mean(), 3),
                     "中位数%": round(g.median(), 2),
                     "亏损超5%占比": round((g < -5).mean(), 3)})
print(pl.DataFrame(recs).write_csv(None))

# ---------- 组合层面回测 ----------
# 假设：每日等权买入候选池全部（受 MAX_PER_DAY 限制），T+1 开盘全部卖出。
# 收益按日聚合后再复利，避免「每天笔数不同 → 笔数多的日子权重被放大」。
print("\n" + "=" * 100)
print("3. 组合回测（每日等权、T+1开盘清仓、按日收益复利）")
print("=" * 100)


def portfolio(df, max_per_day=5, top_by=None):
    """按日聚合，返回逐日收益序列与汇总指标。"""
    x = df.filter(pl.col("r_gap").is_not_null())
    if x.height == 0:
        return None
    daily = []
    for dt, g in x.group_by("date", maintain_order=True):
        g = g.sort("consecutive_limit_ups", descending=True)
        if top_by:
            g = g.sort(top_by, descending=True)
        g = g.head(max_per_day)
        daily.append({"date": dt, "ret": g["r_gap"].mean() / 100.0, "n": g.height})
    dd = pl.DataFrame(daily).sort("date")
    r = dd["ret"].to_numpy()
    eq = np.cumprod(1 + r)
    # 最大回撤
    peak = np.maximum.accumulate(eq)
    mdd = ((eq / peak) - 1).min()
    ann = eq[-1] ** (252 / len(r)) - 1 if len(r) > 1 else 0
    sharpe = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0
    return {"交易日": len(r), "总收益%": round((eq[-1] - 1) * 100, 1),
            "年化%": round(ann * 100, 1), "夏普": round(sharpe, 2),
            "最大回撤%": round(mdd * 100, 1),
            "日胜率": round((r > 0).mean(), 3),
            "平均持仓数": round(dd["n"].mean(), 1)}


recs = []
for lab, c in conds.items():
    for mpd in (1, 3, 5):
        s = ok.filter(c)
        st = portfolio(s, max_per_day=mpd)
        if st:
            st["规则"] = lab
            st["每日上限"] = mpd
            recs.append(st)
out = pl.DataFrame(recs).select(["规则", "每日上限", "交易日", "总收益%", "年化%",
                                "夏普", "最大回撤%", "日胜率", "平均持仓数"])
print(out.write_csv(None))

# ---------- 环境门控的作用 ----------
print("\n" + "=" * 100)
print("4. 环境门控：L2 2-5板 在每种环境下做与不做的差别")
print("=" * 100)
core = ok.filter((pl.col("tag") == "L2主线龙头")
                 & pl.col("consecutive_limit_ups").is_between(2, 5))
recs = []
for ph in sorted(core["phase"].drop_nulls().unique().to_list()):
    s = core.filter(pl.col("phase") == ph)
    g = s["r_gap"].drop_nulls()
    if s.height < 5:
        recs.append({"环境": ph, "n": s.height, "次日高开%": None, "高开率": None, "样本不足": True})
        continue
    recs.append({"环境": ph, "n": s.height, "天数": s["date"].n_unique(),
                 "次日高开%": round(g.mean(), 2), "高开率": round((g > 0).mean(), 3),
                 "中位数%": round(g.median(), 2), "样本不足": False})
print(pl.DataFrame(recs).write_csv(None))

# ---------- 高位板的风险 ----------
print("\n" + "=" * 100)
print("5. 板数上限：L2 主线龙头按板数（剔除一字）")
print("=" * 100)
recs = []
for b in range(1, 11):
    s = core.filter(pl.col("consecutive_limit_ups") == b)
    if s.height < 5:
        continue
    g = s["r_gap"].drop_nulls()
    recs.append({"板数": b, "n": s.height,
                 "次日高开%": round(g.mean(), 2),
                 "高开率": round((g > 0).mean(), 3),
                 "中位数%": round(g.median(), 2),
                 "5%分位%": round(np.percentile(g.to_numpy(), 5), 2),
                 "亏损超5%占比": round((g < -5).mean(), 3)})
print(pl.DataFrame(recs).write_csv(None))
