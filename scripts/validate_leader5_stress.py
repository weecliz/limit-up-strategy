# -*- coding: utf-8 -*-
"""龙头战法 · 第五步：对两个关键结论做对抗性检验。

要检验的两条（都来自第四步，都是「反直觉」结论）：
  A. 缩量(vol_ratio<0.8) 比 连续放量 好得多（5.44% vs 2.26%）——与用户现有过滤器相反
  B. 主线龙头 + 3板 是最强组合（4.01%，亏超5% 仅 2.2%）

反直觉的结论必须经得起：
  1. 时间外推（2019-2022 训练 / 2023-2026 测试），权重和阈值都不改
  2. 分市场环境（6 种环境都要看，不能只在 repair 有效）
  3. 逐年
  4. 置换/随机对照（同日随机抽同样数量的票，看是否只是选到了当天的强势环境）
  5. 与「低换手」是否同源（若同源，只是重复了已知结论）

口径不变：T 日涨停价买入 → T+1 开盘卖出。
"""
import polars as pl
import numpy as np

DATA = "D:/TSP/data"
p = pl.read_parquet("D:/TSP/打板/reports/_leader_panel.parquet")

inst = pl.read_parquet(f"{DATA}/instruments/instruments.parquet").select(
    ["symbol", "name", "float_shares"])
p = p.join(inst, on="symbol", how="left")
lf = pl.scan_parquet(f"{DATA}/kline_daily_enriched/**/*.parquet", hive_partitioning=True)
amt = (lf.select(["symbol", "date", "amount"]).collect()
       .with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
       .sort(["symbol", "date"])
       .with_columns(pl.col("amount").shift(1).over("symbol").alias("amt_prev")))
p = p.join(amt.select(["symbol", "date", "amt_prev"]), on=["symbol", "date"], how="left")
p = p.with_columns([
    pl.col("name").str.contains("ST").fill_null(False).alias("is_st"),
    (pl.col("close") * pl.col("float_shares") / 1e8).alias("cap_yi"),
    (pl.col("amt_yi") * 1e8 / pl.col("amt_prev")).alias("vol_ratio"),
    pl.col("date").str.slice(0, 4).cast(pl.Int32).alias("yr"),
])

BASE = ((~pl.col("is_st")) & (~pl.col("yizi")) & (pl.col("amt_yi") >= 1.0)
        & (pl.col("symbol").str.starts_with("60") | pl.col("symbol").str.starts_with("00")
           | pl.col("symbol").str.starts_with("30")))


def summ(s, lab):
    g = s["r_gap"].drop_nulls()
    if g.len() < 5:
        return None
    return {"口径": lab, "n": g.len(), "天数": s["date"].n_unique(),
            "次日高开%": round(g.mean(), 2),
            "高开率": round((g > 0).mean(), 3),
            "中位数%": round(g.median(), 2),
            "5%分位%": round(float(np.percentile(g.to_numpy(), 5)), 2)}


# ---------- A. 缩量 vs 放量：时间外推 ----------
print("=" * 100)
print("A1. 缩量因子 · 时间外推（阈值 0.8 在训练段固定，测试段不改）")
print("=" * 100)
recs = []
for b in (2, 3, 4):
    for vlab, vc in [("缩量<0.8", pl.col("vol_ratio") < 0.8),
                     ("平量0.8-1.2", pl.col("vol_ratio").is_between(0.8, 1.2)),
                     ("放量>1.2", pl.col("vol_ratio") > 1.2)]:
        for seg, nm in [(pl.col("yr") <= 2022, "2019-2022"), (pl.col("yr") >= 2023, "2023-2026")]:
            s = p.filter(BASE & (pl.col("consecutive_limit_ups") == b) & vc & seg)
            st = summ(s, f"{b}板/{vlab}")
            if st:
                st["区间"] = nm
                recs.append(st)
out = pl.DataFrame(recs).select(["区间", "口径", "n", "天数", "次日高开%", "高开率", "中位数%"])
print(out.write_csv(None))

# ---------- A2. 分环境 ----------
print("\n" + "=" * 100)
print("A2. 缩量 × 市场环境（3板）")
print("=" * 100)
recs = []
for ph in sorted(p["phase"].drop_nulls().unique().to_list()):
    for vlab, vc in [("缩量<0.8", pl.col("vol_ratio") < 0.8), ("放量>1.2", pl.col("vol_ratio") > 1.2)]:
        s = p.filter(BASE & (pl.col("consecutive_limit_ups") == 3) & vc & (pl.col("phase") == ph))
        st = summ(s, vlab)
        if st:
            st["环境"] = ph
            recs.append(st)
print(pl.DataFrame(recs).select(["环境", "口径", "n", "次日高开%", "高开率"]).write_csv(None))

# ---------- A3. 逐年 ----------
print("\n" + "=" * 100)
print("A3. 缩量 × 逐年（3板）")
print("=" * 100)
recs = []
for yr in sorted(p["yr"].drop_nulls().unique().to_list()):
    s = p.filter(BASE & (pl.col("consecutive_limit_ups") == 3) & (pl.col("vol_ratio") < 0.8)
                 & (pl.col("yr") == yr))
    st = summ(s, f"{yr} 3板缩量")
    if st:
        recs.append(st)
print(pl.DataFrame(recs).select(["口径", "n", "次日高开%", "高开率", "中位数%"]).write_csv(None))

# ---------- A4. 与低换手是否同源 ----------
print("\n" + "=" * 100)
print("A4. 缩量 vs 低换手：是否同源（3板内 Spearman + 双变量分组）")
print("=" * 100)
s3 = p.filter(BASE & (pl.col("consecutive_limit_ups") == 3)
              & pl.col("vol_ratio").is_not_null() & pl.col("turnover_rate").is_not_null())
x = s3["vol_ratio"].to_numpy()
y = s3["turnover_rate"].to_numpy()
rx = np.argsort(np.argsort(x)).astype(float)
ry = np.argsort(np.argsort(y)).astype(float)
print(f"  n={len(x)}  vol_ratio 与 turnover_rate 的 Spearman = {np.corrcoef(rx, ry)[0,1]:+.3f}")

med_t = s3["turnover_rate"].median()
med_v = s3["vol_ratio"].median()
recs = []
for vlab, vc in [("缩量", pl.col("vol_ratio") <= med_v), ("放量", pl.col("vol_ratio") > med_v)]:
    for tlab, tc in [("低换手", pl.col("turnover_rate") <= med_t), ("高换手", pl.col("turnover_rate") > med_t)]:
        s = s3.filter(vc & tc)
        g = s["r_gap"].drop_nulls()
        if g.len() < 10:
            continue
        recs.append({"量能": vlab, "换手": tlab, "n": g.len(),
                     "次日高开%": round(g.mean(), 2), "中位数%": round(g.median(), 2)})
print(pl.DataFrame(recs).write_csv(None))

# ---------- B. 主线龙头 + 3板 的稳健性 ----------
print("\n" + "=" * 100)
print("B1. 主线龙头 3板 · 时间外推")
print("=" * 100)
rules = {
    "3板 全部": (pl.col("consecutive_limit_ups") == 3),
    "3板+缩量": (pl.col("consecutive_limit_ups") == 3) & (pl.col("vol_ratio") < 0.8),
    "3板+主线龙头(L2)": (pl.col("consecutive_limit_ups") == 3) & (pl.col("tag") == "L2主线龙头"),
    "3板+主线内(L3)": (pl.col("consecutive_limit_ups") == 3) & (pl.col("tag") == "L3主线内最高板"),
    "3板+主线龙头+缩量": (pl.col("consecutive_limit_ups") == 3) & (pl.col("tag") == "L2主线龙头")
                          & (pl.col("vol_ratio") < 0.8),
    "3板+主线内+缩量": (pl.col("consecutive_limit_ups") == 3) & (pl.col("tag") == "L3主线内最高板")
                        & (pl.col("vol_ratio") < 0.8),
}
recs = []
for lab, c in rules.items():
    for seg, nm in [(pl.col("yr") <= 2022, "2019-2022"), (pl.col("yr") >= 2023, "2023-2026")]:
        s = p.filter(BASE & c & seg)
        st = summ(s, lab)
        if st:
            st["区间"] = nm
            recs.append(st)
print(pl.DataFrame(recs).select(["区间", "口径", "n", "天数", "次日高开%", "高开率", "中位数%", "5%分位%"]).write_csv(None))

print("\n" + "=" * 100)
print("B2. 「3板+主线内+缩量」逐年 + 分环境")
print("=" * 100)
core = BASE & (pl.col("consecutive_limit_ups") == 3) & (pl.col("tag") == "L3主线内最高板") \
       & (pl.col("vol_ratio") < 0.8)
recs = []
for yr in sorted(p["yr"].drop_nulls().unique().to_list()):
    st = summ(p.filter(core & (pl.col("yr") == yr)), f"{yr}")
    if st:
        recs.append(st)
print("逐年:")
print(pl.DataFrame(recs).select(["口径", "n", "次日高开%", "高开率"]).write_csv(None))
recs = []
for ph in sorted(p["phase"].drop_nulls().unique().to_list()):
    st = summ(p.filter(core & (pl.col("phase") == ph)), ph)
    if st:
        recs.append(st)
print("分环境:")
print(pl.DataFrame(recs).select(["口径", "n", "次日高开%", "高开率"]).write_csv(None))

# ---------- C. 随机对照 ----------
print("\n" + "=" * 100)
print("C. 随机对照：同日随机抽同样数量的 2/3 板票（1000 次），看主线标签是否真有超额")
print("=" * 100)
rng = np.random.default_rng(20261202)
for b in (2, 3):
    for tag in ("L2主线龙头", "L3主线内最高板"):
        s = p.filter(BASE & (pl.col("consecutive_limit_ups") == b) & (pl.col("tag") == tag))
        if s.height < 30:
            continue
        actual = s["r_gap"].drop_nulls().mean()
        # 同日的全体 b 板票作为该日候选池
        pool = p.filter(BASE & (pl.col("consecutive_limit_ups") == b))
        by_day = {dt: g["r_gap"].drop_nulls().to_numpy()
                  for dt, g in pool.group_by("date", maintain_order=True)}
        cnt = s.group_by("date").len()
        sims = []
        for _ in range(1000):
            tot = []
            for dt, k in cnt.iter_rows():
                arr = by_day.get(dt)
                if arr is None or len(arr) == 0:
                    continue
                idx = rng.integers(0, len(arr), size=min(k, len(arr)))
                tot.append(arr[idx].mean())
            if tot:
                sims.append(np.mean(tot))
        sims = np.array(sims)
        pctl = (sims < actual).mean()
        print(f"  {b}板 {tag}: 实际 {actual:+.2f}%  随机均值 {sims.mean():+.2f}%  "
              f"实际所在分位 {pctl*100:.1f}%")
