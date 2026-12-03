"""大样本合规参数搜索：在日线口径 11 万样本上找有没有可交易的正 alpha。

方法学（这几条决定结论是否可信，不要删）
--------------------------------------
1. **样本外切分**：训练集 = 2019–2023，测试集 = 2024–2026。只在训练集上
   挑选组合，测试集只用来验证，不参与挑选。
2. **多重比较校正**：一次搜索几十个组合，即使全是噪声也会有若干"显著"。
   因此对每个组合同时报训练/测试，并做**零假设对照**——在测试集上随机
   抽取同样笔数的样本，看随机子集的收益分布，判断"最优组合"是否落在噪声范围内。
3. **不允许用未来信息**：
   * ``gap = open_1/pre_close - 1`` 是 T+1 09:25 竞价产生，T+1 开盘即可知
   * ``gap_q`` 是当日池内截面排名，同一时点可知
   * ``eps = gap - gap_hat``，``gap_hat`` 取近 250 日**历史**参考池（不含当日）
   * ``score`` 只用 T 日及之前的因子
   * 出场 E0p/E0/E1/E3 全部只用买入日之后的日线 OHLC
4. **口径缺口（必须一并披露）**：日线打分缺 D1 封板（0.30）/ D3 板块（0.20）/
   D6 资金（0.10）；无 f30 竞价量能过滤；无 10:00 状态机出场；真一字封死
   6.16% 已剔除。因此本搜索的上限是「日线可见信息」的 alpha。

结论口径：如果训练集最优组合在测试集上转负，或落在随机子集分布内，则
判定「日线口径无可交易 alpha」；只有训练与测试同时为正且超出噪声范围，
才值得继续投入分钟线数据。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import config as C  # noqa: E402

PANEL = r"D:\TSP\data_bs\panel_daily_only.parquet"
OUT = r"D:\TSP\打板\logs\param_search.log"
COST = (C.DEFAULT.commission * 2 + C.DEFAULT.stamp
        + C.DEFAULT.buy_slip + C.DEFAULT.sell_slip)
SPLIT = "2024-01-01"
RNG = np.random.default_rng(42)


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def add_returns(p: pl.DataFrame) -> pl.DataFrame:
    """加 E0p/E0/E1/E3 四套固定出场的净收益（均为日线可算）。"""
    p = p.filter(pl.col("open_1") > 0)
    p = p.with_columns([
        (pl.col("close_2") * pl.col("f_2") / (pl.col("open_1") * pl.col("f_1"))
         - 1 - COST).alias("r_e0p"),
        (pl.col("open_2") * pl.col("f_2") / (pl.col("open_1") * pl.col("f_1"))
         - 1 - COST).alias("r_e1"),
        (pl.col("_c3") * pl.col("_f3") / (pl.col("open_1") * pl.col("f_1"))
         - 1 - COST).alias("r_e0"),
    ])
    return p


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()
    p = pl.read_parquet(PANEL)
    log(f"面板 {p.height} 条，成本 {COST * 100:.3f}%")

    # 剔除真一字（无法定价）
    dead = p.filter(
        (pl.col("open_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
        & (pl.col("low_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
    ).select(["symbol", "date"])
    p = p.join(dead, on=["symbol", "date"], how="anti")
    p = add_returns(p)
    log(f"可定价 {p.height} 条")

    # 池内 score 五分位（T 日可知）
    p = p.with_columns(
        (((pl.col("score").rank("average").over("date") - 1)
          / pl.col("score").count().over("date").cast(pl.Float64)) * 5)
        .cast(pl.Int32).clip(0, 4).alias("_sq"))

    tr = p.filter(pl.col("date") < pl.lit(SPLIT).str.to_date())
    te = p.filter(pl.col("date") >= pl.lit(SPLIT).str.to_date())
    log(f"训练集 {tr.height} 条（2019–2023） / 测试集 {te.height} 条（2024–2026）\n")

    def m(df: pl.DataFrame, col: str = "r_e0p") -> tuple[float, int]:
        a = df[col].drop_nulls().to_numpy().astype(float)
        a = a[np.isfinite(a)]
        return (float(a.mean() * 100) if a.size else np.nan, int(a.size))

    # ---------- 候选组合（全部布尔表达式，预先声明，不做反复手调） ----------
    F = {
        "全池（基线）": pl.lit(True),
        # gap 方向
        "gap_q<=0.10": pl.col("gap_q") <= 0.10,
        "gap_q<=0.20": pl.col("gap_q") <= 0.20,
        "gap_q<=0.30": pl.col("gap_q") <= 0.30,
        "gap<0": pl.col("gap") < 0,
        "gap<0 且 gap_q<=0.20": (pl.col("gap") < 0) & (pl.col("gap_q") <= 0.20),
        "gap>0 且 gap_q>=0.90（追强）": (pl.col("gap") > 0) & (pl.col("gap_q") >= 0.90),
        # eps 方向
        "eps<=0": pl.col("eps") <= 0,
        "eps<=-0.03": pl.col("eps") <= -0.03,
        "eps>=+0.02": pl.col("eps") >= 0.02,
        "eps<=-0.05 且 gap_q<=0.20": (pl.col("eps") <= -0.05) & (pl.col("gap_q") <= 0.20),
        # score 方向
        "score Q1（最低分）": pl.col("_sq") == 0,
        "score Q5（最高分，v6.6 方向）": pl.col("_sq") == 4,
        "score Q1 且 gap_q<=0.20": (pl.col("_sq") == 0) & (pl.col("gap_q") <= 0.20),
        # 连板数
        "首板": pl.col("consecutive_limit_ups") == 1,
        "连板>=2": pl.col("consecutive_limit_ups") >= 2,
        "首板 且 gap_q<=0.20": ((pl.col("consecutive_limit_ups") == 1)
                              & (pl.col("gap_q") <= 0.20)),
        "首板 且 gap<0": ((pl.col("consecutive_limit_ups") == 1)
                        & (pl.col("gap") < 0)),
        # 市值 / 换手（F10=ln 流通市值, F09=换手相对）
        "小市值（F10 后 30%）": pl.col("F10") <= pl.col("F10").quantile(0.30),
        "大市值（F10 前 30%）": pl.col("F10") >= pl.col("F10").quantile(0.70),
        "低换手（F09 后 30%）": pl.col("F09") <= pl.col("F09").quantile(0.30),
        "高换手（F09 前 30%）": pl.col("F09") >= pl.col("F09").quantile(0.70),
        "小市值 且 gap_q<=0.20": ((pl.col("F10") <= pl.col("F10").quantile(0.30))
                              & (pl.col("gap_q") <= 0.20)),
        # v6.6 原始入场层（对照）
        "v6.6 入场层（原样）": ((pl.col("gap_q") >= C.GAP_Q_LOW)
                            & (pl.col("gap_q") <= C.GAP_Q_HIGH)
                            & (pl.col("gap").abs() <= C.GAP_CAP)
                            & (pl.col("eps") <= C.EPS_OVERDRAFT)),
    }

    rows = []
    for name, expr in F.items():
        a, b = tr.filter(expr), te.filter(expr)
        v_tr, n_tr = m(a)
        v_te, n_te = m(b)
        rows.append({"组合": name, "训练笔数": n_tr, "训练均值%": v_tr,
                     "测试笔数": n_te, "测试均值%": v_te})
    res = pl.DataFrame(rows).sort("训练均值%", descending=True)

    log("=== A. E0p（T+1 开盘买 / T+2 收盘卖，持 1 天）===")
    log(f"{'组合':40s} {'训练笔数':>8s} {'训练均值':>9s} {'测试笔数':>8s} {'测试均值':>9s}")
    for r in res.iter_rows(named=True):
        log(f"{r['组合']:40s} {r['训练笔数']:8d} {r['训练均值%']:+9.3f} "
            f"{r['测试笔数']:8d} {r['测试均值%']:+9.3f}")

    # ---------- 零假设：测试集随机子集的收益分布 ----------
    log("\n=== B. 零假设对照（测试集随机抽取同笔数，1000 次）===")
    te_all = te["r_e0p"].drop_nulls().to_numpy()
    for label, name in (("最好训练组合", res["组合"][0]),
                        ("gap_q<=0.10", "gap_q<=0.10"),
                        ("score Q1", "score Q1（最低分）")):
        if name not in F:
            continue
        v_te, n_te = m(te.filter(F[name]))
        if not n_te:
            continue
        draws = np.array([RNG.choice(te_all, n_te, replace=False).mean() * 100
                          for _ in range(1000)])
        pct = float((draws >= v_te).mean() * 100)
        log(f"  {label}={name}: 测试 {v_te:+.3f}%（{n_te} 笔）；"
            f"随机同笔数均值 {draws.mean():+.3f}%，"
            f"P10={np.percentile(draws, 10):+.3f}% P90={np.percentile(draws, 90):+.3f}%；"
            f"随机≥实测的概率 {pct:.1f}%")

    # ---------- 换出场规则：同一批组合在 E0/E1/E0p 下的表现 ----------
    log("\n=== C. 出场规则敏感性（全池 vs 最优训练组合）===")
    best = res["组合"][0]
    for col, lab in (("r_e0p", "E0p 持1天"), ("r_e0", "E0 持2天"), ("r_e1", "E1 开卖")):
        v1, n1 = m(tr, col)
        v2, n2 = m(te, col)
        b1, _ = m(tr.filter(F[best]), col)
        b2, _ = m(te.filter(F[best]), col)
        log(f"  {lab:10s} 全池 训练{v1:+7.3f}%/测试{v2:+7.3f}%   "
            f"{best} 训练{b1:+7.3f}%/测试{b2:+7.3f}%")

    # ---------- 逐年（检验是否任何一年为正） ----------
    log("\n=== D. 逐年（全池 E0p）===")
    for y in sorted(te["date"].dt.year().unique().to_list()):
        v, n = m(te.filter(pl.col("date").dt.year() == y))
        log(f"  测试集 {y}: {v:+7.3f}%（{n} 笔）")
    for y in sorted(tr["date"].dt.year().unique().to_list()):
        v, n = m(tr.filter(pl.col("date").dt.year() == y))
        log(f"  训练集 {y}: {v:+7.3f}%（{n} 笔）")

    # ---------- 最终判定 ----------
    ok = res.filter((pl.col("训练均值%") > 0) & (pl.col("测试均值%") > 0)
                    & (pl.col("测试笔数") >= 100))
    log("\n=== E. 判定 ===")
    if not ok.height:
        log("  训练集与测试集同时为正（且测试笔数>=100）的组合：**0 个**")
        log("  → 日线口径下未找到可交易 alpha；扩样（分钟线）无法把结构性负收益翻正，"
            "应先改变策略假设本身")
    else:
        log(f"  同时为正的组合 {ok.height} 个：")
        for r in ok.iter_rows(named=True):
            log(f"    {r['组合']}: 训练 {r['训练均值%']:+.3f}% / "
                f"测试 {r['测试均值%']:+.3f}%（{r['测试笔数']} 笔）")
        log("  → 仍需零假设对照与成本敏感性检验，勿直接采信")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
