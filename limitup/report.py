# -*- coding: utf-8 -*-
"""端到端编排与报告产出（§9.8 偏差披露 + §10 校验清单 + §11 报告）。

一份报告必须同时回答四个问题，缺一即不完整：

1. **因子是否有效**（§9.6 IC 剥离表，``L_fix`` 标签）
2. **策略是否赚钱**（§9.3 每笔口径，``L_real``/``L_tradable`` 标签）
3. **赚的是池子的 β 还是分数的 α**（§9.9 基准对照）
4. **哪些门没关闭**（§10 G1–G24）

落盘口径（AGENTS.md 2.4）：CSV 一律中文列名 + UTF-8 BOM。
"""
from __future__ import annotations

import datetime as dt
import os
import sys

import numpy as np
import polars as pl

from . import config as C
from . import backtest as bt
from . import baseline as bl
from . import data_loader as dl
from . import evaluate as ev
from . import exit_ab as ex
from . import factors as fx
from . import gates as gt
from . import labels as lb
from . import normalize as nz
from . import scoring as sc

_SCRIPTS = os.path.join(C.ROOT, "scripts")


def _writer():
    """复用 ``scripts/csv_zh.py``（AGENTS.md 2.4 要求中文表头 + BOM）。"""
    if _SCRIPTS not in sys.path:
        sys.path.insert(0, _SCRIPTS)
    from csv_zh import write_csv_zh
    return write_csv_zh


# ------------------------------------------------------------------ 数据装配
def usable_minute_days(min_cov: float = 0.95) -> list[str]:
    """分钟线可用的回测日（剔除 11-16 退化日与覆盖不足的边缘日）。

    判据是**必须存在 ``mi==600`` 的 10:00 bar**——状态机的判定时点就在这一根。
    用 ``mi >= 600`` 会把从 10:49 才开始的退化日（11-16，首根 mi=649）误判为
    覆盖 100%，这里改判等值。
    """
    out = []
    for d in dl.minute_days():
        if dl.minute_coverage(d) < 1000:
            continue
        pool = dl.load_daily([d]).filter(pl.col("is_sealed"))
        if not pool.height:
            continue
        bars = dl.load_minute(d, pool["symbol"].to_list())
        have = (bars.filter(pl.col("mi") == C.MI_1000)
                .select(pl.col("symbol").n_unique()).item())
        if have / pool.height >= min_cov:
            out.append(d)
    return out


def load_window(days: list[str], lookback: int = 270) -> tuple[pl.DataFrame, dict]:
    """装载日线面板与分钟线字典（分钟线只保留相关标的，控制内存）。

    日线必须向前多取 ``lookback`` 天：F09/F17/F18/F21/F23 的滚动窗口需要
    250 个交易日，窗口太短这些因子会整列缺失。
    """
    all_days = dl.trading_days()
    start = max(all_days.index(days[0]) - lookback, 0)
    win = list(all_days[start:all_days.index(days[-1]) + 1])
    daily = lb.add_forward_fields(dl.load_daily(None if len(win) > 260 else win))
    daily = daily.filter(pl.col("date").is_in(
        [dt.date.fromisoformat(d) for d in win]))

    # 分钟线：只保留窗口内曾进过涨停池或可能被持有的标的
    pool_syms = set(
        daily.filter(pl.col("date").is_in([dt.date.fromisoformat(d) for d in days]))
        .filter(pl.col("is_sealed") | pl.col("is_touched"))["symbol"].to_list())
    minutes = {}
    for d in days:
        m = dl.load_minute(d, sorted(pool_syms))
        if m.height:
            minutes[d] = m
    return daily, minutes


def build_panel(daily: pl.DataFrame, minutes: dict) -> tuple[pl.DataFrame, list[str]]:
    """因子 → 两级归一化 → 维度分 → 池内合成分。"""
    f = fx.build_all(daily, minutes)
    factors = fx.available_factors(f)
    z = nz.zscore_frame(f, factors)
    z = nz.dimension_scores(z)
    return sc.score_within_pool(z), factors


# ------------------------------------------------------------------ 一键盘
def attribution(days: list[str], scored: pl.DataFrame, minutes: dict,
                summary: dict, baselines: pl.DataFrame,
                exits: pl.DataFrame, exit_mode: str = "E2c") -> dict:
    """§9.2 归因五版本（R-48 补充）。

    ``V1`` 完整（env 门槛 + score 排序 + 状态机）；逐项拆掉一个模块，差值即该
    模块的贡献。要求所有基准与策略**同一退出规则**，否则差值混入出场贡献。
    """
    v1 = summary.get("net均值%")
    if v1 is None:
        return {}

    # V2 去 env 门槛
    sig = bt.build_signals(days, scored, use_env_gate=False)
    if sig.height:
        sig = bt.attach_f30(sig, scored, minutes)
    cand, drop = bt.prepare_trades(sig, scored, minutes, C.DEFAULT, exit_mode)
    v2 = bt.summarize(bt.simulate(cand, C.DEFAULT, "expect")[0],
                      C.DEFAULT, drop).get("net均值%")

    # V3 去 score 排序（随机 K 只，同池同退出规则）
    v3 = None
    if baselines is not None and baselines.height:
        r = baselines.filter(pl.col("基准").str.contains("随机K"))
        if r.height:
            v3 = r["net均值%"][0]

    # V4 去状态机（固定 close_2 = E0）
    v4 = None
    if exits is not None and exits.height:
        r = exits.filter(pl.col("版本") == "E0")
        if r.height:
            v4 = r["net均值%"][0]

    def diff(v):
        return None if v is None or v1 is None else v1 - v

    return {"V1 完整": v1, "V2 去env门槛": v2, "V3 去score排序": v3,
            "V4 去状态机": v4,
            "择时贡献": diff(v2), "选股贡献": diff(v3), "持有规则贡献": diff(v4)}


def build(days: list[str] | None = None, lookback: int = 270,
          use_env_gate: bool = True, exit_mode: str = "E2c",
          stage1: str = "score", verbose: bool = True) -> dict:
    """跑完整链路，返回所有中间产物（供报告与校验复用）。"""
    days = days or usable_minute_days()
    log = (lambda m: print(m, flush=True)) if verbose else (lambda m: None)
    log(f"[1/7] 装载 {days[0]}..{days[-1]}（{len(days)} 个交易日）")
    daily, minutes = load_window(days, lookback)

    log("[2/7] 因子 → 归一化 → 打分")
    scored, factors = build_panel(daily, minutes)

    log("[3/7] 生成信号（T 日选股，T+1 竞价买入）")
    sig = bt.build_signals(days, scored, use_env_gate=use_env_gate, stage1=stage1)
    if sig.height:
        sig = bt.attach_f30(sig, scored, minutes)
    log("[4/7] 入场判定 + 成交概率 + 状态机路径")
    cand, drop = bt.prepare_trades(sig, scored, minutes, C.DEFAULT, exit_mode)
    opened, dropped_slot, slots = bt.simulate(cand, C.DEFAULT, "expect")
    summary = bt.summarize(opened, C.DEFAULT, drop)
    summary_lower = bt.summarize(bt.simulate(cand, C.DEFAULT, "lower")[0], C.DEFAULT)
    summary_upper = bt.summarize(bt.simulate(cand, C.DEFAULT, "upper")[0], C.DEFAULT)

    log("[5/7] 出场 A/B + 基准对照")
    exits = ex.compare_exits(cand, scored, minutes) if cand.height else pl.DataFrame()
    pool = bl.expand_pool(days, scored, use_env_gate=False)
    # R-48：基准必须与策略**同一退出规则**，不能用 E0 去比 E2c
    baselines = (bl.run_baselines(pool, scored, minutes, mode=exit_mode)
                 if pool.height else pl.DataFrame())
    baselines = (bl.strategy_vs_baseline(summary.get("net均值%"), baselines)
                 if baselines.height else baselines)

    log("[6/7] 因子检验（IC / 分层 / 相关性）")
    pool_lab = scored.filter(pl.col("is_sealed") & pl.col("L_fix").is_not_null())
    ftable = (ev.factor_report(pool_lab, factors + ["score"])
              if pool_lab.height else pl.DataFrame())
    layered = (ev.layered_ic(pool_lab, "score") if pool_lab.height
               else pl.DataFrame())

    log("[7/7] 校验门")
    tiers = bt.three_tiers(cand) if cand.height else pl.DataFrame()
    cmp = compare_stage1(days, scored, minutes, exit_mode)
    attrib = attribution(days, scored, minutes, summary, baselines, exits, exit_mode)
    # §9.9 天花板口径：全池等权 net（不限 gap），取基准表里的「全池等权」行
    pool_net = None
    if baselines.height:
        row = baselines.filter(pl.col("基准").str.contains("全池等权"))
        if row.height and row["net均值%"][0] is not None:
            pool_net = float(row["net均值%"][0])
    disclosure = build_disclosure(
        cand=cand, drop=drop, opened=opened, dropped_slot=dropped_slot,
        slots=slots, summ=summary, lower=summary_lower, upper=summary_upper,
        tiers=tiers, daily=scored, signals=sig, days=days, pool_net=pool_net)

    return {
        "days": days, "daily": daily, "scored": scored, "factors": factors,
        "exit_mode": exit_mode, "stage1": stage1, "stage1_cmp": cmp,
        "attribution": attrib,
        "signals": sig, "cand": cand, "drop": drop, "opened": opened,
        "dropped_slot": dropped_slot, "slots": slots, "summary": summary,
        "summary_lower": summary_lower, "summary_upper": summary_upper,
        "exits": exits, "baselines": baselines, "factor_table": ftable,
        "layered": layered, "tiers": tiers, "disclosure": disclosure,
        "pool": pool, "minutes": minutes,
    }


def compare_stage1(days: list[str], scored: pl.DataFrame,
                   minutes: dict, exit_mode: str = "E2c") -> pl.DataFrame:
    """§7.1 Gate-A2 落地：追强 TopK 与单阶段 ``eps`` 的对照。

    G2 用 IC 判方向（``IC_resid < 0`` → 取消 Stage1），但 IC 衡量的是**全池**
    截面相关，而策略只取 TopK、只持有 1 天——口径不同，架构该不该改必须实测。
    复用已打好的 ``scored``/``minutes``，只重跑选股与模拟。
    """
    rows = []
    for s1, label in (("score", "追强（TopK by score）"),
                      ("eps", "单阶段（gap 带内取 eps 最低）")):
        sig = bt.build_signals(days, scored, stage1=s1)
        if sig.height:
            sig = bt.attach_f30(sig, scored, minutes)
        cand, drop = bt.prepare_trades(sig, scored, minutes, C.DEFAULT, exit_mode)
        opened = bt.simulate(cand, C.DEFAULT, "expect")[0]
        s = bt.summarize(opened, C.DEFAULT, drop)
        rows.append({
            "阶段": label, "信号数": sig.height,
            "候选笔数": cand.height, "成交笔数": opened.height,
            "net均值%": s.get("net均值%"), "胜率%": s.get("胜率%"),
            "盈亏比": s.get("盈亏比"), "平均持有天数": s.get("平均持有天数"),
        })
    return pl.DataFrame(rows)


# ------------------------------------------------------------------ §9.8 披露
def _resid_dist(dropped: pl.DataFrame, daily: pl.DataFrame) -> dict:
    """被剔除样本的 ``L_tradable`` 分位（P10/P50/P90）。"""
    if dropped is None or not dropped.height:
        return {}
    d = (dropped.select(["symbol", "signal_date"]).unique()
         .with_columns(pl.col("signal_date").cast(pl.Utf8).str.slice(0, 10)
                       .str.to_date().alias("_d")))
    j = d.join(daily.select(["symbol", pl.col("date").alias("_d"), "L_tradable"]),
               on=["symbol", "_d"], how="left").filter(
        pl.col("L_tradable").is_not_null())
    if not j.height:
        return {}
    v = j["L_tradable"].to_numpy()
    return {"P10%": float(np.percentile(v, 10) * 100),
            "P50%": float(np.percentile(v, 50) * 100),
            "P90%": float(np.percentile(v, 90) * 100),
            "样本数": int(v.size)}


def _break_event_dist(trades: pl.DataFrame) -> dict:
    """单日炸板次数分布与平均炸板时长（§9.8）。"""
    if trades is None or not trades.height or "break_cnt" not in trades.columns:
        return {}
    b = trades["break_cnt"].to_numpy()
    return {"无炸板笔数": int((b == 0).sum()),
            "炸板1次": int((b == 1).sum()),
            "炸板2次": int((b == 2).sum()),
            "炸板>=3次": int((b >= 3).sum()),
            "平均炸板时长分钟": float(trades["break_min"].mean() or 0)}


def _cross_adj(trades: pl.DataFrame) -> dict:
    """持仓区间跨除权除息的笔数与占比（R-45 披露项）。"""
    if trades is None or not trades.height:
        return {}
    ev_ = dl.adj_events()
    n_cross = 0
    for r in trades.iter_rows(named=True):
        try:
            b = dt.date.fromisoformat(str(r["buy_date"])[:10])
            x = dt.date.fromisoformat(str(r["exit_date"])[:10])
        except (ValueError, TypeError):
            continue
        sub = ev_.filter((pl.col("symbol") == r["symbol"])
                         & (pl.col("trade_date") > b) & (pl.col("trade_date") <= x))
        if sub.height:
            n_cross += 1
    return {"跨除权笔数": n_cross,
            "占比%": n_cross / trades.height * 100,
            "说明": "收益按 f=close/raw_close 折算，跨除权不应产生假亏损"}


def _fail_rate(drop: pl.DataFrame) -> dict:
    """成交受限（买不到 / 概率过低）在**全部信号候选**中的占比。

    分母必须用``候选 + 废弃``，只除以废弃数会把"gap 过弱"等非成交问题
    也算成成交受限。
    """
    if drop is None or not drop.height or "drop_reason" not in drop.columns:
        return {}
    bad = drop.filter(pl.col("drop_reason").str.contains("买不到|成交概率"))
    if not bad.height:
        return {"成交受限笔数": 0, "占全部废弃信号%": 0.0,
                "涉及信号日": 0, "日均": 0.0}
    n_pos = bad.select(pl.col("signal_date").n_unique()).item() \
        if "signal_date" in bad.columns else 0
    return {"成交受限笔数": bad.height,
            "占全部废弃信号%": bad.height / drop.height * 100,
            "涉及信号日": n_pos,
            "日均": bad.height / n_pos if n_pos else None}


def _valid_days(signals: pl.DataFrame, days: list[str]) -> dict:
    sig_days = set(signals["_signal_date"].to_list()) if (
        signals is not None and signals.height) else set()
    return {"窗口交易日": len(days),
            "产生信号的交易日": len(sig_days),
            "未开仓交易日": len(days) - len(sig_days),
            "未开仓占比%": (len(days) - len(sig_days)) / len(days) * 100
            if days else None}


def _f(v, nd: int = 2, suffix: str = "") -> str:
    """None 安全的数字格式化（披露表里大量可选值）。"""
    if v is None:
        return "NA"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if x != x:            # NaN
        return "NA"
    return f"{x:.{nd}f}{suffix}"


def build_disclosure(**kw) -> pl.DataFrame:
    """§9.8 的二十二项，逐项一行。"""
    cand = kw["cand"]
    drop = kw["drop"]
    opened = kw["opened"]
    dslot = kw["dropped_slot"]
    slots = kw["slots"]
    summ = kw["summ"]
    daily = kw["daily"]
    rows: list[dict] = []

    def add(item: str, value, detail: str = "") -> None:
        rows.append({"披露项": item, "数值": value, "说明": detail})

    # 1 成交概率分布
    h = ev.fill_histogram(cand)
    add("成交概率分布（R-57）",
        " / ".join(f"{r['档位']} {r['笔数']}" for r in h.iter_rows(named=True))
        if h.height else None, "候选笔数按 p_fill 分档")
    # 2 一字板占比与分型
    fm = ev.fill_mode_split(cand)
    add("一字板分型",
        " / ".join(f"{r['fill_mode']} {r['笔数']}" for r in fm.iter_rows(named=True))
        if fm.height else None, "auction=非一字；open_board=竞价一字盘中开板")
    # 3 成交失败率
    fr = _fail_rate(drop)
    add("成交受限率",
        f"{fr.get('成交受限笔数')} 笔 / {_f(fr.get('占全部废弃信号%'))}%",
        f"涉及 {fr.get('涉及信号日')} 个信号日；"
        "p_fill<0.2 与买不到的样本在此计数，未开仓")
    # 4 买得到 vs 买不到
    fv = ev.fill_vs_nofill(cand)

    def _fv(r: dict) -> str:
        if not r["笔数"]:
            return f"{r['分档']}: 0 笔（无样本）"
        return f"{r['分档']}: {r['笔数']}笔 {_f(r['平均收益%'])}%"

    add("买得到 vs 买不到（R-59）",
        " / ".join(_fv(r) for r in fv.iter_rows(named=True))
        if fv.height else None,
        "有空档 → 该档差值无法评估，只能报结论分档"
        + ("（本窗口空档：" + "、".join(
            r["分档"] for r in fv.iter_rows(named=True) if not r["笔数"]) + "）"
           if fv.height and any(not r["笔数"] for r in fv.iter_rows(named=True))
           else ""))
    # 5 三档成交
    t3 = kw["tiers"]
    add("三档成交（R-58）",
        " / ".join(f"{r['档位']}: {_f(r['net均值%'], 3)}%"
                   for r in t3.iter_rows(named=True)) if t3.height else None,
        f"上界-下界差 {_f(t3['上界-下界差%'][0], 3)}%"
        if t3.height and t3["上界-下界差%"][0] is not None else "")
    # 6 天花板（§9.9：ceiling = 全池、不限 gap 的均值，不是被 gap 规则削过的候选集）
    ce = ev.ceiling(cand, opened, pool_net=kw.get("pool_net"))
    add("策略天花板（R-60）",
        f"ceiling={_f(ce.get('ceiling%'), 3)}% "
        f"net/ceiling={_f(ce.get('net/ceiling'), 2)}" if ce else None,
        (ce.get("判读", "") + f"；口径：{ce['口径']}") if ce else "")
    # 7 被剔除样本 resid
    rd = _resid_dist(drop, daily)
    add("被剔除样本 L_tradable 分位",
        f"P10 {_f(rd.get('P10%'))}% / P50 {_f(rd.get('P50%'))}% / "
        f"P90 {_f(rd.get('P90%'))}%" if rd else None,
        f"样本 {rd.get('样本数')} 笔" if rd else "")
    # 8 有效交易日
    vd = _valid_days(kw["signals"], kw["days"])
    add("有效交易日", f"{vd['产生信号的交易日']} / {vd['窗口交易日']}",
        f"未开仓 {vd['未开仓交易日']} 天（{_f(vd['未开仓占比%'], 1)}%）")
    # 9/10 LOCKED
    ls = ev.locked_stats(opened)
    add("LOCKED 占比",
        f"{ls.get('LOCKED笔数')} 笔 / {ls.get('LOCKED总天数')} 天", "")
    add("LOCKED_UP 占比（R-51）",
        f"{ls.get('LOCKED_UP笔数')} 笔 / {ls.get('LOCKED_UP总天数')} 天", "")
    # 11 持有天数
    hd_ = ev.hold_distribution(opened)
    add("持有天数分布",
        " / ".join(f"{r['持有天数']} {r['笔数']}" for r in hd_.iter_rows(named=True))
        if hd_.height else None, "")
    # 12 右尾贡献
    tail = ex._tail_contrib(opened.filter(pl.col("ret_net").is_not_null())
                            ["ret_net"].to_numpy(), 0.05) if opened.height else None
    add("右尾贡献（前5%笔数）", _f(tail, 1, "%"),
        ">50% → 收益依赖极端样本")
    # 13 剔除 top1%
    dt1 = ev.drop_top_pct_net(opened)
    add("剔除 top1% 后 net（R-53）",
        f"{_f(dt1.get('原始net%'), 3)}% → {_f(dt1.get('剔除后net%'), 3)}%"
        if dt1 else None, dt1.get("结论", ""))
    # 14 卖飞率 A/B
    fa = ex.sell_fly_rate(opened, daily, "A")
    fb = ex.sell_fly_rate(opened, daily, "B")
    add("卖飞率 A / B",
        f"A {_f(fa.get('卖飞率%'))}% / B {_f(fb.get('卖飞率%'))}%",
        f"A 分母 {fa.get('分母笔数')}，B 分母 {fb.get('分母笔数')}")
    # 15 宽限回封率
    gr = ex.grace_recovery_rate(opened)
    add("宽限回封率", _f(gr.get("宽限回封率%"), 2, "%"),
        f"回封 {gr.get('回封次数')} / 总炸板 {gr.get('总炸板次数')}；阈值 >40%")
    # 16 炸板事件分布
    be = _break_event_dist(opened)
    add("炸板事件分布",
        f"0次 {be.get('无炸板笔数')} / 1次 {be.get('炸板1次')} / "
        f"2次 {be.get('炸板2次')} / >=3次 {be.get('炸板>=3次')}" if be else None,
        f"平均炸板时长 {_f(be.get('平均炸板时长分钟'), 1)} 分钟" if be else "")
    # 17 洗盘 vs 出货
    bs = ex.break_type_split(opened)
    add("洗盘型 vs 出货型",
        " / ".join(f"{r['分型']}: {r['笔数']}笔 {_f(r['平均收益%'])}%"
                   for r in bs.iter_rows(named=True)) if bs.height else None, "")
    # 18 D0
    d0 = ev.d0_loss_stats(opened)
    add("D0 不可卖损失",
        f"{d0.get('D0跌破笔数')} 笔 / 平均 {_f(d0.get('D0平均损失%'))}%"
        if d0.get("D0跌破笔数") else "0 笔", "")
    # 19 份额约束损耗
    ds = ev.dropped_stats(dslot)
    add("份额约束损耗（R-49）",
        f"{dslot.height} 条" if dslot is not None and dslot.height else "0 条",
        f"按原因：{ds['drop_reason'].to_list()}" if ds.height else "份额满被放弃的信号")
    # 20 份额占用
    su = ev.slot_usage(slots)
    add("份额占用率时序",
        f"平均 {_f(su.get('平均占用率%'), 1)}% / >80% 天占比 "
        f"{_f(su.get('占用率>80%天数占比%'), 1)}%" if su else None, "")
    # 21 跨除权
    ca = _cross_adj(opened)
    add("跨除权样本（R-45）",
        f"{ca.get('跨除权笔数')} 笔 / {_f(ca.get('占比%'), 1)}%" if ca else None,
        ca.get("说明", ""))
    # 22 制度断点
    bp = ev.breakpoint_split(opened)
    add("制度断点分组（R-54）",
        " / ".join(f"{r['分组']}: {r['笔数']}笔 {_f(r['net均值%'])}%"
                   for r in bp.iter_rows(named=True)) if bp.height else None,
        "创业板 2020-08-24 起改 20%")
    return pl.DataFrame(rows, infer_schema_length=None)


# ------------------------------------------------------------------ 落盘
def _md_table(df: pl.DataFrame, max_rows: int = 40) -> str:
    if df is None or not df.height:
        return "_（无数据）_\n"
    d = df.head(max_rows)
    cols = d.columns
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join(":--" for _ in cols) + " |"]
    for r in d.iter_rows(named=True):
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                if v != v:            # NaN
                    cells.append("")
                else:
                    cells.append(f"{v:.4f}" if abs(v) < 1e4 else f"{v:.1f}")
            elif v is None:
                cells.append("")
            elif isinstance(v, (pl.Date, dt.date)):
                cells.append(str(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _resolve_gates(R: dict) -> pl.DataFrame:
    """把可判定的门全部喂给 ``gates.collect``。"""
    fa = ex.sell_fly_rate(R["opened"], R["scored"], "A")
    fb = ex.sell_fly_rate(R["opened"], R["scored"], "B")
    return gt.collect(
        g2=gt.g2(R["factor_table"], R.get("stage1_cmp")),
        summary=R["summary"],
        trades=R["opened"],
        baseline=R["baselines"],
        scored=R["scored"],
        factors=R["factors"],
        g6=gt.g6(R["layered"]),
        g8=gt.g8(R.get("attribution")),
        factor_table=R["factor_table"],
        exit_tbl=R["exits"],
        recovery=ex.grace_recovery_rate(R["opened"]),
        grace_sens=ex.param_sensitivity(R["cand"], R["scored"], R["minutes"])
        if R["cand"].height else None,
        break_split=ex.break_type_split(R["opened"]),
        hold_sens=ex.max_hold_sensitivity(R["cand"], R["scored"], R["minutes"])
        if R["cand"].height else None,
        fly_a=fa, fly_b=fb,
        g13=gt.g13(R["opened"]),
        # R-48：基准与策略必须同一退出规则
        baseline_modes={R.get("exit_mode", "E2c")},
        slots=R["slots"], dropped=R["dropped_slot"],
        cand=R["cand"], tiers=R["tiers"],
        fill_split=ev.fill_vs_nofill(R["cand"]),
        disclosure=R["disclosure"],
    )


def _signal_view(sig: pl.DataFrame) -> pl.DataFrame:
    """信号落盘视图：只留可读字段，去掉 z_* 中间列与前瞻字段。

    前瞻字段（``open_1/close_1/L_fix``…）属于未来信息，放在信号表里
    容易被误当作当日可用字段，故只在因子/成交明细里露面。
    """
    if sig is None or not sig.height:
        return sig
    keep = [c for c in ("symbol", "name", "_signal_date", "score", "score_pct",
                        "gap", "gap_hat", "eps", "gap_q", "f30",
                        "consecutive_limit_ups", "amount", "turnover_rate",
                        "D1_seal", "D2_turn", "D4_position", "D5_character")
            if c in sig.columns]
    fac = [c for c in sig.columns if c[:1] == "F" and len(c) <= 4]
    return sig.select(keep + fac).rename({"_signal_date": "signal_date"})


def write(R: dict, outdir: str | None = None,
          stamp: str | None = None) -> dict:
    """落盘 CSV + Markdown 摘要，返回路径字典。"""
    write_csv = _writer()
    stamp = stamp or dt.datetime.now().strftime("%Y%m%d_%H%M")
    outdir = outdir or C.REPORTS
    os.makedirs(outdir, exist_ok=True)
    p = lambda name: os.path.join(outdir, f"{stamp}_{name}.csv")  # noqa: E731

    g = _resolve_gates(R)
    files = {}
    pairs = [
        ("因子IC", R["factor_table"]), ("分层IC", R["layered"]),
        ("出场AB", R["exits"]), ("基准对照", R["baselines"]),
        ("三档成交", R["tiers"]), ("信号", _signal_view(R["signals"])),
        ("成交明细", R["opened"]), ("废弃信号", R["drop"]),
        ("份额时序", R["slots"]), ("校验门", g), ("偏差披露", R["disclosure"]),
        ("阶段对照", R.get("stage1_cmp")),
    ]
    for name, df in pairs:
        if df is None or not df.height:
            continue
        path = p(name)
        write_csv(df, path)
        files[name] = path

    md = _render_md(R, g, stamp)
    mdp = os.path.join(outdir, f"{stamp}_回测报告.md")
    with open(mdp, "w", encoding="utf-8") as fh:
        fh.write(md)
    files["报告"] = mdp
    return files


def _render_md(R: dict, g: pl.DataFrame, stamp: str) -> str:
    s = R["summary"]
    L = []
    L.append(f"# 涨停打板打分模型 v6.6 回测报告（{stamp}）\n")
    L.append("> 参数状态：多数为**先验值**，未经校准。凡标注「先验」「未定」的参数，"
             "结论不得当作已验证。详见 `limitup/config.py` 的 `PARAM_STATUS`。\n")

    L.append("\n## 1 样本与口径\n")
    L.append(f"- 回测窗口：{R['days'][0]} ~ {R['days'][-1]}，共 **{len(R['days'])} 个交易日**。"
             "窗口由分钟线可得性决定（10:00 判定 + 炸板宽限都需要分钟线）。\n")
    L.append(f"- 关键限制：**{len(R['days'])} 天 / {s.get('笔数')} 笔**，"
             "任何年化数字都无统计意义，只用于检查链路是否自洽。\n")
    L.append("- 标签口径：因子检验用 `L_fix`（`close_1/open_1−1`）；"
             "业绩用 `L_real`（状态机卖出）。二者不混用（R-47）。\n")
    L.append("- 收益口径：`ret = sell_raw·f_sell / (buy_raw·f_buy) − 1`（R-45），"
             "跨除权不会产生假亏损。\n")
    L.append("- `gap_hat` 用**近 250 日已实现 `gap` 的封板样本**分桶求中位数"
             "（§7.2.1），当期样本按参考集切点落箱；用当日截面算会前视。\n")

    L.append("\n## 2 核心指标（期望档 = 按 p_fill 抽样）\n")
    # 列转 Utf8：混排 int/float 时 polars 会把整列升级成 Float64，整数变 12.0000
    L.append(_md_table(pl.DataFrame({
        "指标": list(s.keys()),
        "值": [str(v) if isinstance(v, int) else
              ("" if v is None else f"{v:.4f}") for v in s.values()]})))
    L.append("\n三档成交（G23）——上界=全成交、下界=一字全放弃、期望=MC：\n")
    L.append(_md_table(R["tiers"]))
    t3 = R["tiers"]
    if (t3 is not None and t3.height and "上界-下界差%" in t3.columns
            and t3["上界-下界差%"][0] is not None
            and abs(float(t3["上界-下界差%"][0])) < 1e-9):
        L.append("> 三档在本窗口完全重合：候选 `p_fill` 全为 1（无一只一字板），"
                 "成交假设退化成单点，差值必然为 0。这**不是**三档机制失效，"
                 "而是样本里没有低成交概率的票——结论对 `QUEUE_DISCOUNT` 不敏感。\n")

    L.append("\n## 3 赚的是 α 还是池子的 β（§9.9）\n")
    L.append("策略 `net` 必须与**同一池子**的基准比。若「随机 K 只」与策略接近，"
             "说明分数没有增量。\n")
    L.append(_md_table(R["baselines"]))

    at = R.get("attribution")
    if at:
        L.append("\n### 3.1 归因分解（§9.2 V1–V4）\n")
        L.append("逐项关掉一个模块，差值即该模块的贡献。所有基准与策略使用"
                 "**同一退出规则**，否则差值会混入出场贡献（R-48）。\n")
        keys = ["V1 完整", "V2 去env门槛", "V3 去score排序", "V4 去状态机"]
        contrib = ["择时贡献", "选股贡献", "持有规则贡献"]
        L.append(_md_table(pl.DataFrame({
            "版本": keys + contrib,
            "net均值%": [_f(at.get(k), 3) for k in keys + contrib],
        })))
        pick = at.get("选股贡献")
        if pick is not None:
            L.append(f"> 选股贡献 **{pick:+.3f}pp**（V1 − V3）："
                     + ("分数排序优于随机 K 只，打分本身有增量。"
                        if pick > 0 else
                        "分数排序**不如**随机 K 只，打分在此窗口没有增量。")
                     + "\n")

    L.append("\n## 4 出场 A/B（§9.5）\n")
    L.append("判据：E2c 相对 E0 的增量必须来自**右尾延长**；只少卖亏损票说明意图错位。\n")
    L.append(_md_table(R["exits"]))

    L.append("\n## 5 因子有效性（§9.6，标签 `L_fix`）\n")
    L.append("`IC_gap` 是因子对竞价涨幅的解释力，`IC_resid` 才是策略真实收益的解释力。"
             "「清零」= 只解释 gap，不贡献 α。\n")
    L.append(_md_table(R["factor_table"], max_rows=60))
    ft = R["factor_table"]
    if ft is not None and ft.height:
        sr = ft.filter(pl.col("因子") == "score")
        if sr.height and sr["IC_resid"][0] is not None \
                and sr["IC_resid"][0] <= 0:
            L.append(f"> **核心发现**：`score` 的 `IC_resid="
                     f"{sr['IC_resid'][0]:+.4f}`（t="
                     f"{sr['IC_resid_t'][0]:+.2f}）为负，而 `IC_gap` 为正。"
                     "按 §7.1 三分支，这意味着**池内追强是负 alpha**。\n")

    # §7.1 Gate-A2 的落地对照：IC 判方向只是第一步，架构要不要改必须实测
    cmp = R.get("stage1_cmp")
    if cmp is not None and cmp.height:
        L.append("\n### 5.1 Stage1 架构对照（§7.1 Gate-A2 落地）\n")
        L.append("`IC` 衡量**全池**截面相关，策略只取 TopK 且只持有 1 天，"
                 "口径不同，故直接用实测对照代替 IC 符号推断：\n")
        L.append(_md_table(cmp))
        sc_row = cmp.filter(pl.col("阶段").str.contains("追强"))
        ep_row = cmp.filter(pl.col("阶段").str.contains("单阶段"))
        if sc_row.height and ep_row.height:
            a = sc_row["net均值%"][0]
            b = ep_row["net均值%"][0]
            if a is not None and b is not None:
                # summary/baseline 的 net均值% 已是百分数（3.89 表示 3.89%）
                diff = b - a
                verdict = ("单阶段更优 → 按 G2 取消追强" if b > a
                           else "追强仍然更优 → IC 符号不足以否定 Stage1")
                L.append(f"> 单阶段相对追强 **{diff:+.3f}pp**（{a:.2f}% → "
                         f"{b:.2f}%）。判读：{verdict}。"
                         "注意本窗口仅十余笔，方向可参考、幅度不可信。\n")

    L.append("\n## 6 偏差披露（§9.8，22 项）\n")
    L.append(_md_table(R["disclosure"], max_rows=60))

    L.append("\n## 7 校验清单（§10）\n")
    L.append(f"状态汇总：**{gt.summary_line(g)}**；已判定项通过率 "
             f"**{gt.closed_ratio(g):.0%}**（「无法判定」不计入分母）。\n")
    L.append(_md_table(g, max_rows=60))

    # gates.py 的硬规定：无法判定的门必须显式列出，否则报告不通过（G14）
    bad = g.filter(pl.col("状态").is_in(["不通过", "部分", "无法判定"]))
    if bad.height:
        L.append("\n**未关闭的门**（不通过 / 部分 / 无法判定）：\n")
        for r in bad.iter_rows(named=True):
            L.append(f"- `{r['校验项']}`（{r['状态']}）：{r['判定']}"
                     f" — {r['实测值']}"
                     + (f"；{r['说明']}" if r["说明"] else ""))
        L.append("")

    L.append("\n## 8 数据约束与已知偏差\n")
    L.append("| 约束 | 影响 | 处置 |\n| :-- | :-- | :-- |")
    L.append("| 分钟线全市场仅 13 天 | 回测窗口 = 11 个可用交易日 | 只做链路校验，"
             "不做参数校准 |")
    L.append("| 无 9:25 集合竞价封单量 | `p_fill` 走 `QUEUE_DISCOUNT=0.5` 分支 | "
             "G22 无法关闭 |")
    L.append("| `auction_vol_1` 用 09:31 首根 bar | 含连续竞价量，**高估**成交概率 | "
             "方向偏乐观，已披露 |")
    L.append("| 概念/行业为当前快照，无生效日 | F13–F16 存在前视偏差 | "
             "板块因子结论降级 |")
    L.append("| 封单额/资金类指标未落库 | F03/F04/F24–F27 未实施 | D1 缺两因子，"
             "D6 整维缺失 |")
    L.append("| `gap_hat` 环境三分位退化 | 窗口内同一 env 值只有一档，实际退化为"
             "「五分位 × 全池」一维表 | 冷启动分支，已披露 |")
    L.append("| 上市日期覆盖 44% | 次新剔除不完全 | F12 未实施 |\n")
    return "\n".join(L)


def main(days: list[str] | None = None) -> dict:
    R = build(days)
    files = write(R)
    print("\n落盘：")
    for k, v in files.items():
        print(f"  {k}: {v}")
    return files


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
