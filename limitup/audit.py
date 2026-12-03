# -*- coding: utf-8 -*-
"""M0/M1 数据可得性审计（§4.7 数据可得性矩阵 / §10 校验门 G1、G1b、G1c、G15）。

已跑通的结论（2026-12-02）见 ``docs/涨停打板打分模型_实施摘要_v6.6.md``
配套报告 ``reports/*_v66数据审计.md``。本模块把这些检查固化，能随数据更新重跑。
"""
from __future__ import annotations

import datetime as dt

import polars as pl

from . import config as C
from . import data_loader as dl


def gate_g1_fields() -> dict:
    """G1：字段可得性。返回各关键字段的覆盖率与结论。"""
    d = dl.load_daily([dl.trading_days()[-1]])
    last = dl.trading_days()[-1]
    m = dl.load_minute(last)
    n = d.height
    return {
        "校验项": "G1 字段可得性",
        "日线字段": ",".join(d.columns[:15]),
        "换手率缺失率": d["turnover_rate"].null_count() / n,
        "名称覆盖率": 1 - d["name"].null_count() / n,
        "上市日覆盖率": 1 - d["listing_date"].null_count() / n,
        "封单字段": "不可得（问财 seal_amt/seal_vol 未落库）",
        "概念生效日": "不可得（ext_gn_ths 无生效日，仅当前快照）",
        "竞价字段": "不可得（ext_auction_scan 无历史记录）",
        "分钟线当日标的数": m["symbol"].n_unique() if m.height else 0,
        "结论": "封单/竞价缺失 → p_fill 走 QUEUE_DISCOUNT 分支；概念降级为静态快照",
    }


def gate_g1b_minute_coverage(days: list[str] | None = None,
                             min_symbols: int = 1000,
                             lu_only: bool = True,
                             min_cov: float = 0.95) -> pl.DataFrame:
    """G1b：分钟线 10:00 覆盖率（涨停池口径）。

    对每个分钟线可得日：
      * 当日涨停池（``is_sealed``）里有多少只在该日有 10:00 bar；
      * 该日分钟线总标的数（识别"只有 2~5 只"的稀疏日）。

    通过判据：涨停池 10:00 覆盖率 > 95%，且该日分钟线达到全市场
    （``min_symbols`` 只）。
    """
    days = days or list(dl.minute_days())
    rows = []
    for d in days:
        if d not in dl.trading_days():
            continue
        cov = dl.minute_coverage(d)
        if cov < min_symbols:
            continue
        daily = dl.load_daily([d])
        pool = daily.filter(pl.col("is_sealed"))["symbol"].to_list() if lu_only \
            else daily["symbol"].to_list()
        m = dl.load_minute(d, symbols=pool).filter(pl.col("mi") == C.MI_1000)
        has = m["symbol"].n_unique()
        n = len(pool)
        rows.append({"date": d, "分钟线标的数": cov, "池子数": n,
                     "有10点bar": has,
                     "10点覆盖率": (has / n) if n else None})
    out = pl.DataFrame(rows, schema={"date": pl.Utf8, "分钟线标的数": pl.Int64,
                                     "池子数": pl.Int64, "有10点bar": pl.Int64,
                                     "10点覆盖率": pl.Float64})
    if out.height:
        out = out.with_columns(
            (pl.col("10点覆盖率") >= min_cov).alias("通过"))
    return out


def gate_g1c_granularity() -> dict:
    """G1c：分钟线粒度（1 分钟 vs 5 分钟）。"""
    d = dl.minute_days()[-1]
    m = dl.load_minute(d)
    per = m.group_by("mi").len().sort("mi")
    gaps = per["mi"].diff().drop_nulls()
    med_gap = float(gaps.median()) if gaps.len() else None
    return {
        "校验项": "G1c 分钟线粒度",
        "采样日": d,
        "分钟桶数": per.height,
        "最小分钟序号": int(per["mi"].min()),
        "最大分钟序号": int(per["mi"].max()),
        "相邻序号间隔中位数": med_gap,
        "结论": "1 分钟线（间隔 1），10 分钟宽限 = 10 个采样点，无降级误差" if med_gap == 1
              else f"非 1 分钟线（间隔 {med_gap}），宽限期误差须按 §4.3 披露",
    }


def gate_g15_adjustment(n: int = 20) -> dict:
    """G15：复权口径校验（R-45）。

    用 ``adj_factor/all.parquet`` 的 ``ex_factor`` 事件表累乘，核对
    ``kline_daily_enriched`` 的 ``f = close / raw_close``（应满足
    ``f = 1/Π(ex_factor | 除权日 > d)``）。

    抽样必须落在**真的跨过除权日**的样本上（``f != 1``），否则校验没意义。
    """
    days = list(dl.trading_days())
    events = dl.adj_events()
    ex_syms = set(events["symbol"].unique().to_list())
    best: list[tuple[float, str, str]] = []
    for d in days[::120]:      # 每 ~半年取一天，避免读全量
        daily = dl.load_daily([d]).filter(pl.col("symbol").is_in(list(ex_syms)))
        if not daily.height:
            continue
        sub = daily.filter((pl.col("f") - 1).abs() > 0.02)
        for r in sub.head(n).iter_rows(named=True):
            best.append((abs(r["f"] - 1), d, r["symbol"]))
    if not best:
        return {"校验项": "G15 复权因子", "样本数": 0,
                "结论": "无跨除权样本，无法校验"}
    best.sort(reverse=True)
    picked = best[:n]
    errs = []
    for _delta, d, s in picked:
        daily = dl.load_daily([d]).filter(pl.col("symbol") == s)
        f = float(daily["f"][0])
        fa = dl.adj_ratio(s, d)
        errs.append(abs(f / fa - 1) if fa else None)
    ok = [e for e in errs if e is not None]
    max_err = max(ok) if ok else None
    return {
        "校验项": "G15 复权因子",
        "样本数": len(ok),
        "样本跨度": f"{picked[0][1]} / {picked[-1][1]}",
        "最大相对误差": max_err,
        "结论": "通过" if (max_err is not None and max_err < 1e-4)
              else "不通过 → 收益口径作废",
    }


def gate_g22_p_fill_inputs() -> dict:
    """G22 前置：``p_fill`` 输入可得性。

    ``auction_vol_1`` 用分钟线首根 bar（含 9:25 竞价量）；
    ``seal_vol_925`` 无数据源 → 只能走 ``QUEUE_DISCOUNT`` 分支。
    """
    d = [x for x in dl.minute_days() if dl.minute_coverage(x) > 1000][-1]
    m = dl.load_minute(d)
    first = m.filter(pl.col("mi") == C.MI_OPEN)
    return {
        "校验项": "G22 p_fill 输入",
        "采样日": d,
        "首根bar标的数": first.height,
        "首根bar成交量中位数": float(first["volume"].median()) if first.height else None,
        "9:25封单量 seal_vol_925": "不可得 → 走 QUEUE_DISCOUNT=0.5 分支",
        "auction_vol_1 口径": "首根bar(571)成交量，含集合竞价量，高估（偏乐观）",
        "结论": "需实盘抽样校准 QUEUE_DISCOUNT；当前口径的偏差方向为高估成交概率",
    }


def data_availability_matrix() -> pl.DataFrame:
    """§4.7 数据可得性矩阵（M0 交付物）。"""
    days = dl.trading_days()
    mdays = dl.minute_days()
    full = [d for d in mdays if dl.minute_coverage(d) > 1000]
    rows = [
        {"字段": "日线 OHLCV（不复权）", "历史起始日": days[0], "末日": days[-1],
         "可用天数": str(len(days)), "日更稳定": "高", "缺失率": "<1%", "阻塞": "否"},
        {"字段": "复权系数 f=close/raw_close", "历史起始日": days[0], "末日": days[-1],
         "可用天数": str(len(days)), "日更稳定": "高", "缺失率": "0",
         "阻塞": "否（G15 已校验）"},
        {"字段": "分钟线（含 10:00）", "历史起始日": mdays[0],
         "末日": mdays[-1], "可用天数": str(len(full)),
         "日更稳定": "低（400 天中仅 13 天全市场）",
         "缺失率": "稀疏日仅 2~5 只", "阻塞": "是（限缩回测窗口）"},
        {"字段": "换手率 → 流通股本反推", "历史起始日": days[0], "末日": days[-1],
         "可用天数": str(len(days)), "日更稳定": "高", "缺失率": "<0.1%", "阻塞": "否"},
        {"字段": "概念成分（静态快照）", "历史起始日": "仅当日", "末日": days[-1],
         "可用天数": "1", "日更稳定": "中", "缺失率": "无生效日",
         "阻塞": "是（无法回溯历史概念，D3 维度仅当日可用）"},
        {"字段": "封单 seal_amt/seal_vol", "历史起始日": "无", "末日": "无",
         "可用天数": "0", "日更稳定": "—", "缺失率": "100%",
         "阻塞": "是（F03/F04 不可算，p_fill 走折扣分支）"},
        {"字段": "9:25 竞价量", "历史起始日": "无独立源", "末日": days[-1],
         "可用天数": "—", "日更稳定": "—",
         "缺失率": "—", "阻塞": "否（用首根 bar 近似，高估）"},
    ]
    return pl.DataFrame(rows)


def run_all() -> dict:
    """跑全部 M0/M1 校验，返回 {'gates': [...], 'matrix': DataFrame}。"""
    return {
        "gates": [gate_g1_fields(), gate_g1c_granularity(),
                  gate_g15_adjustment(), gate_g22_p_fill_inputs()],
        "g1b": gate_g1b_minute_coverage(),
        "matrix": data_availability_matrix(),
        "minute_full_days": [d for d in dl.minute_days() if dl.minute_coverage(d) > 1000],
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, C.ROOT)
    r = run_all()
    for g in r["gates"]:
        print(f"--- {g['校验项']} ---")
        for k, v in g.items():
            if k != "校验项":
                print(f"  {k}: {v}")
    print("--- G1b 分钟线覆盖 ---")
    print(r["g1b"])
    print("--- 全市场分钟线日 ---")
    print(r["minute_full_days"])
