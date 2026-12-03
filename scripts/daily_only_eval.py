"""纯日线全样本可行性评估：不用任何分钟线，能对多少样本、验证哪些结论。

背景
----
本地 1 分钟线只有 13 天全市场覆盖，状态机只能验 11 个交易日 / 7 笔。
baostock 5 分钟线可扩到 1600+ 天，但账号被拉黑（err=10001011），且全量需
20–42 小时。本脚本量化「完全不要分钟线」能做到什么。

能做的（日线字段足够）
    * 入场层：``gap = open_1/pre_close - 1``、``gap_hat``（历史参考池分桶
      中位数，§7.2.1）、``eps = gap - gap_hat``、池内 ``gap_q``
    * 打分：``score`` 退化为 D2 换手/D4 位置/D5 股性 三维（见下方缺口）
    * 出场层 E0 / E0p / E1 / E3：``holding._fixed_exit`` 只需日线 OHLC
    * 全池基准、按年分层 —— 只需 ``L_fix`` 标签

做不到的（必须分钟线）
    * D1 封板维度 30% 权重（F01 首封时刻 / F02 炸板次数 / F06 板上成交占比 /
      F07a 尾盘开板）—— 4 个因子全是分钟线口径
    * ``f30`` 竞价量能比（``F30_MIN=0.03`` 是入场放行条件之一）
    * ``p_fill`` 一字板成交概率：真一字封死 6.16% 的样本无法定价，只能剔除
    * 状态机 E2a/E2b/E2c（10:00 判定 + 炸板宽限）—— 本脚本全部不做

因此本脚本测的是「**日线打分 + gap/eps 入场过滤 + 固定出场**」的 alpha，
不是 v6.6 完整策略。结论口径必须写清，不能与 11 天窗口的 7 笔混谈。
"""
from __future__ import annotations

import atexit
import os
import sys
import time
from typing import Any

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import config as C  # noqa: E402
from limitup import data_loader as dl  # noqa: E402
from limitup import decision as dc  # noqa: E402
from limitup import labels as lb  # noqa: E402
from limitup import report as rp  # noqa: E402
from limitup import scoring as sc  # noqa: E402

OUT = r"D:\TSP\打板\logs\daily_only_eval.log"


_LOG_FH: list[Any] = []  # 延迟打开的句柄，避免每行日志都 open/close


def _close_log() -> None:
    if _LOG_FH:
        _LOG_FH[0].close()
        _LOG_FH.clear()


atexit.register(_close_log)  # 中途异常退出也要落盘，否则最后几行日志丢失


def log(msg: str) -> None:
    print(msg, flush=True)
    if not _LOG_FH:
        _LOG_FH.append(open(OUT, "a", encoding="utf-8"))  # noqa: SIM115
    _LOG_FH[0].write(msg + "\n")
    _LOG_FH[0].flush()


def stats(ret: np.ndarray, name: str, extra: dict | None = None) -> dict:
    a = ret[np.isfinite(ret)]
    if not a.size:
        return {"组": name, "笔数": 0}
    d = {"组": name, "笔数": int(a.size),
         "均值%": round(float(a.mean() * 100), 4),
         "中位%": round(float(np.median(a) * 100), 4),
         "胜率%": round(float((a > 0).mean() * 100), 2),
         "5%分位%": round(float(np.percentile(a, 5) * 100), 2),
         "95%分位%": round(float(np.percentile(a, 95) * 100), 2)}
    if extra:
        d.update(extra)
    return d


def show(rows: list[dict]) -> None:
    for r in rows:
        log("  " + "  ".join(f"{k}={v}" for k, v in r.items()))


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    _close_log()
    with open(OUT, "w", encoding="utf-8"):
        pass  # 清空上一轮日志
    t0 = time.time()
    daily = lb.add_forward_fields(dl.load_daily(None))
    log(f"载入日线 {daily.height} 行 / {daily['symbol'].n_unique()} 只 / "
        f"{daily['date'].n_unique()} 天，{time.time() - t0:.1f}s")

    pool_all = daily.filter(pl.col("is_sealed") & pl.col("gap").is_not_null())
    log(f"封板且有 gap 的样本 {pool_all.height} 条 / "
        f"{pool_all['symbol'].n_unique()} 只 / {pool_all['date'].n_unique()} 天")
    by_year = (pool_all.group_by(pl.col("date").dt.year().alias("年"))
               .agg(pl.len().alias("n")).sort("年"))
    log("按年：" + " ".join(f"{r['年']}={r['n']}"
                          for r in by_year.iter_rows(named=True)))

    # ---- 成交可定价性 ----
    ow = pool_all.filter(pl.col("open_1") >= pl.col("limit_px_1") - C.LIMIT_EPS)
    ob = ow.filter(pl.col("low_1") < pl.col("limit_px_1") - C.LIMIT_EPS)
    dead = ow.join(ob.select(["symbol", "date"]), on=["symbol", "date"],
                   how="anti")
    log(f"\n成交可定价性：非一字 {pool_all.height - ow.height}"
        f"（p_fill=1）；盘中开板 B 类 {ob.height}（p_fill=1，按涨停价买）；"
        f"真一字封死 {dead.height}（{dead.height / pool_all.height:.2%}，"
        f"无竞价量 → 无法定价）")
    dead_keys = dead.select(["symbol", "date"])

    # ---- 逐日 gap_hat（近 250 日参考池）+ eps ----
    # 全量 800 万行一次算 z 分会 OOM（实测 numpy 分配 40KB 就失败），故按年
    # 分批；滚动的历史参考池跨年传递，不切断 250 日窗口。
    log("\n逐日算 gap_hat（近 250 日参考池）与 eps，按年分批以控内存 ...")
    e = sc.build_env_score(daily)
    env = {str(r["date"])[:10]: r["env_score_prev"] for r in e.iter_rows(named=True)}
    del e

    years = sorted(pool_all["date"].dt.year().unique().to_list())
    hist_parts: list[pl.DataFrame] = []   # 已处理年份的 (date, score, gap, _d, _env)
    rows = []
    factors: list[str] = []
    for y in years:
        ty = time.time()
        y0 = pl.lit(f"{y}-01-01").str.to_date()
        y1 = pl.lit(f"{y}-12-31").str.to_date()
        # 打分需要滚动窗口，故带上一年（足够覆盖 F09 的 20 日与 D5 的 250 日）
        lo = pl.lit(f"{y - 2}-01-01").str.to_date()
        sub = daily.filter((pl.col("date") >= lo) & (pl.col("date") <= y1))
        scored, factors = rp.build_panel(sub, {})
        del sub
        sp = scored.filter((pl.col("date") >= y0) & (pl.col("is_sealed"))
                           & pl.col("gap").is_not_null())
        hs = (scored.filter(pl.col("is_sealed") & pl.col("gap").is_not_null())
              .select(["date", "score", "gap"])
              .with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("_d")))
        hs = hs.with_columns(
            pl.col("_d").replace_strict(env, default=None, return_dtype=pl.Float64)
            .alias("_env"))
        del scored
        hist = pl.concat(hist_parts + [hs]) if hist_parts else hs
        hdates = sorted(hist["_d"].unique().to_list())

        for dd in sorted(sp["date"].unique().to_list()):
            ds = dd.isoformat()
            pool = sp.filter(pl.col("date") == dd)
            if pool.height < C.POOL_MIN_N:
                continue
            prev = [x for x in hdates if x < ds][-250:]
            ref = hist.filter(pl.col("_d").is_in(prev)) if prev else None
            pool = pool.with_columns(
                pl.lit(env.get(ds), dtype=pl.Float64).alias("_env"))
            pool = dc.gap_hat_buckets(pool, ref=ref, env_col="_env")
            pool = dc.calc_eps(pool)
            pool = dc.add_gap_quantiles(pool)
            rows.append(pool)
        # 只保留近 260 天历史，控制内存
        keep = sorted(hdates)[-260:]
        hist_parts = [hist.filter(pl.col("_d").is_in(keep))]
        del hs, hist
        log(f"  {y}: {sp.height} 条，累计 {len(rows)} 天，{time.time() - ty:.0f}s")
    p = pl.concat(rows, how="diagonal_relaxed").drop("_env", strict=False)
    # 自建 T+3 收盘：`holding._fixed_exit` 以**买入日**为基准，E0 是 i0+2
    # （= T+3 收盘，持有 2 天），而 labels 只做到 shift(-2)。
    # 必须从**完整日线面板**取，不能对 p 做 shift——p 只含封板日，
    # shift(-3) 会跳到"第 3 个封板日"（可能隔数月），收益能到 ±45%。
    nxt3 = (daily.sort(["symbol", "date"])
            .with_columns([pl.col("raw_close").shift(-3).over("symbol").alias("_c3"),
                           pl.col("f").shift(-3).over("symbol").alias("_f3")])
            .select(["symbol", "date", "_c3", "_f3"]))
    p = p.join(nxt3, on=["symbol", "date"], how="left")
    p.write_parquet(r"D:\TSP\data_bs\panel_daily_only.parquet")
    log(f"面板已缓存 D:/TSP/data_bs/panel_daily_only.parquet")

    log(f"算完 {p.height} 条，{time.time() - t0:.0f}s")
    log(f"可用因子 {len(factors)}: {factors}")
    dims = sorted({c for c in p.columns if c.startswith("D") and "_" in c})
    log(f"可用维度 {dims} ← D1 封板(0.30)/D3 板块(0.20)/D6 资金(0.10) 缺失，"
        f"权重在剩余维度上重新归一")

    # ---- 入场过滤（§7.2.3，去掉 f30 一项）----
    band = p.filter(
        (pl.col("gap_q") >= C.GAP_Q_LOW)
        & (pl.col("gap_q") <= C.GAP_Q_HIGH)
        & (pl.col("gap").abs() <= C.GAP_CAP)
        & (pl.col("eps") <= C.EPS_OVERDRAFT))
    log(f"\n通过 gap 带 + eps 不透支：{band.height}"
        f"（{band.height / p.height:.1%}）")

    cost = C.DEFAULT.commission * 2 + C.DEFAULT.stamp \
        + C.DEFAULT.buy_slip + C.DEFAULT.sell_slip
    log(f"合计成本 {cost * 100:.3f}%")

    def _net(t: pl.DataFrame, px: pl.Series, fs: pl.Series,
             gross: bool = False) -> np.ndarray:
        """复权口径 R-45：``px*f_sell/(open_1*f_1) - 1 - 成本``。"""
        r = px * fs / (t["open_1"] * t["f_1"]) - 1
        if not gross:
            r = r - cost
        return r.to_numpy().astype(float)

    def r_e0(t: pl.DataFrame, name: str, gross: bool = False) -> dict:
        """E0：T+1 开盘买、T+3 收盘卖（持有 2 天）。"""
        t = t.filter(pl.col("open_1") > 0).drop_nulls(["_c3", "_f3"])
        if not t.height:
            return {"组": name, "笔数": 0}
        return stats(_net(t, t["_c3"], t["_f3"], gross), name)

    def r_e0p(t: pl.DataFrame, name: str, gross: bool = False) -> dict:
        """E0p：T+1 开盘买、T+2 收盘卖（持有 1 天）。"""
        t = t.filter(pl.col("open_1") > 0)
        if not t.height:
            return {"组": name, "笔数": 0}
        return stats(_net(t, t["close_2"], t["f_2"], gross), name)

    def r_e1(t: pl.DataFrame, name: str, gross: bool = False) -> dict:
        """E1：T+1 开盘买、T+2 开盘卖。"""
        t = t.filter(pl.col("open_1") > 0)
        if not t.height:
            return {"组": name, "笔数": 0}
        return stats(_net(t, t["open_2"], t["f_2"], gross), name)

    live = band.join(dead_keys, on=["symbol", "date"], how="anti")
    log(f"剔除真一字后 {live.height} 条")

    allp = p.filter(pl.col("open_1") > 0)
    log("\n=== E0（T+1 开盘买 / T+3 收盘卖，持有 2 天）===")
    show([r_e0(allp, "全池封板（不限 gap）"), r_e0(live, "gap带+eps过滤")])
    log("\n=== E0p（T+1 开盘买 / T+2 收盘卖，持有 1 天）===")
    show([r_e0p(allp, "全池封板（不限 gap）"), r_e0p(live, "gap带+eps过滤")])
    log("\n=== E1（T+1 开盘买 / T+2 开盘卖）===")
    show([r_e1(allp, "全池封板（不限 gap）"), r_e1(live, "gap带+eps过滤")])

    # 毛收益：判断是不是"买入即亏"（成本 0.35% 之外的下跌）
    log("\n=== 毛收益（不加成本）vs 净收益 ===")
    show([r_e0p(allp, "全池 毛收益", gross=True),
          r_e0p(live, "gap带 毛收益", gross=True)])

    # 同一 11 天窗口对照 v6.6 的 7 笔
    w0 = pl.lit("2026-11-17").str.to_date()
    w1 = pl.lit("2026-12-02").str.to_date()
    inwin = live.filter((pl.col("date") >= w0) & (pl.col("date") <= w1))
    log(f"\n=== 同一 11 天窗口日线口径 {inwin.height} 条 vs v6.6 报告 7 笔 ===")
    show([r_e0p(inwin, "窗口内 E0p 全部候选"),
          r_e0p(inwin.sort("score", descending=True, nulls_last=True)
                .group_by("date", maintain_order=True).head(C.K_MAX),
                f"窗口内 score Top{C.K_MAX}/日 E0p")])

    # ---- score 有没有 alpha：池内分位分层 ----
    log("\n=== score 分层（E0，gap带内，score 池内五分位）===")
    lay = live.with_columns(
        (pl.col("score").rank("average").over("date") - 0.5)
        / pl.col("score").count().over("date") * 5)
    lay = lay.with_columns(pl.col("score").rank("average").over("date")
                           .alias("_rk"))
    lay = lay.with_columns(
        ((pl.col("_rk") - 1) / pl.col("_rk").count().over("date")
         * 5).cast(pl.Int32).clip(0, 4).alias("_q"))
    out = []
    for q in range(5):
        g = lay.filter(pl.col("_q") == q)
        r = r_e0(g, f"Q{q + 1}")
        out.append(r)
    show(out)

    # ---- 单阶段：gap 带内 eps 最低 K 只 ----
    log(f"\n=== 单阶段（gap 带内 eps 最低，每日 ≤{C.K_MAX} 只，E0）===")
    top = (live.sort("eps", nulls_last=True)
           .group_by("date", maintain_order=True).head(C.K_MAX))
    show([r_e0(top, f"eps最低≤{C.K_MAX}只/日"),
          r_e0(live.filter(pl.col("eps") <= C.EPS_STD), "eps<-1%（标准预期差）"),
          r_e0(live.filter(pl.col("eps") <= C.EPS_DEEP), "eps<-3%（深度预期差）")])

    # ---- 按年稳定性 ----
    log("\n=== 按年稳定性（E0，gap带+eps 过滤）===")
    out = []
    for y in sorted(live["date"].dt.year().unique().to_list()):
        out.append(r_e0(live.filter(pl.col("date").dt.year() == y), str(y)))
    show(out)

    log(f"\n总耗时 {time.time() - t0:.0f}s")
    _close_log()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
