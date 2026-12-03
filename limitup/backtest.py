# -*- coding: utf-8 -*-
"""回测层（§7.3.9 份额约束 R-49 / §9.3 收益口径 / §7.2.5 三档成交 R-58）。

逐日模拟（**不得**"每日都能开满 K 笔"）：

  1. 先处理持仓（平仓日 <= 当日 → 释放份额）
  2. ``free_slots = N - 当前持仓数``
  3. 入场候选按 ``eps`` 升序取前 ``free_slots`` 只
  4. 记录被放弃的信号（``dropped_cnt / dropped_eps / dropped 事后收益``）

收益口径（R-45）：``ret = sell_px*sell_f / (buy_px*buy_f) - 1``。
成本（§9.10）：买入滑点 0.10% + 卖出滑点 0.15% + 佣金双边 0.025% + 印花税 0.05%。

三档成交（R-58）：``upper``（全成交）/ ``expect``（按 ``p_fill`` 蒙特卡洛）/
``lower``（一字全放弃）。**只报一档不通过**（G23）。
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from . import config as C
from . import data_loader as dl
from . import decision as dc
from . import holding as hd
from . import labels as lb
from . import scoring as sc


def allocate_slots(signals: pl.DataFrame, holding_cnt: int,
                   n_slots: int = C.N_SLOTS) -> tuple[pl.DataFrame, pl.DataFrame]:
    """§12.1 ``allocate_slots``：按 ``eps`` 升序（预期差越大越优先）。"""
    free = max(n_slots - holding_cnt, 0)
    if not signals.height or free == 0:
        return signals.head(0), signals
    ordered = signals.sort("eps", nulls_last=True)
    return ordered.head(free), ordered.slice(free)


def build_signals(days: list[str], daily: pl.DataFrame,
                  score_col: str = "score",
                  use_env_gate: bool = True,
                  ref_days: int = 250, stage1: str = "score") -> pl.DataFrame:
    """生成 T 日信号（T+1 入场）。返回带 ``gap_hat / eps / gap_q`` 的信号表。

    ``gap_hat`` 必须用**当日之前**已实现的 ``gap`` 算（§7.2.3「按原始五分位 ×
    env 三分位取近 250 日中位数」）。用当日截面算会前视：当日的 ``gap`` 要到
    T+1 09:25 竞价才产生，用它自己的中位数去定 ``eps`` 门槛等于偷看答案。

    ``gap_q`` 则相反，必须在**池内**算（§7.2.3 的"桶内分位"）——它比较的是
    同一批候选股的相对高低，当日横截面正合适；放在 TopK 内会退化成排名。

    ``stage1``：
      * ``"score"``  —— §7.1 默认：按 ``score`` 取 TopK（追强）
      * ``"eps"``    —— §7.1 单阶段替代：G2 判定「追强为负 alpha」时取消
        TopK，改在**可交易 gap 带**内取 ``eps`` 最低的 K 只。
    """
    e = sc.build_env_score(daily)
    env = {str(r["date"]): r["env_score_prev"] for r in e.iter_rows(named=True)}
    # 历史参考池：所有**已实现**可交易的封板样本（gap 已产生）
    hist = (daily.filter(pl.col("is_sealed") & pl.col("gap").is_not_null())
            .select(["date", score_col, "gap"])
            .with_columns([
                pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("_d"),
            ]))
    hist = hist.with_columns(
        pl.col("_d").replace_strict(env, default=None, return_dtype=pl.Float64)
        .alias("_env"))
    hist_dates = hist["_d"].unique().sort().to_list()

    sigs = []
    for d in days:
        day = daily.filter(pl.col("date") == pl.lit(d).str.to_date())
        pool = day.filter(pl.col("is_sealed") & pl.col("gap").is_not_null())
        if pool.height < C.POOL_MIN_N:
            continue
        if use_env_gate and not sc.env_gate(env.get(d)):
            continue
        prev = [x for x in hist_dates if x < d][-ref_days:]
        ref = hist.filter(pl.col("_d").is_in(prev)) if prev else None
        pool = pool.with_columns(
            pl.lit(env.get(d), dtype=pl.Float64).alias("_env"))
        pool = dc.gap_hat_buckets(pool, ref=ref, env_col="_env")
        pool = dc.calc_eps(pool)
        pool = dc.add_gap_quantiles(pool)          # 池内分位
        if stage1 == "eps":
            # 单阶段：先按 §7.2.3 第 2/3 条收窄到可交易 gap 带，再取 eps 最低
            band = pool.filter(
                (pl.col("gap_q") >= C.GAP_Q_LOW)
                & (pl.col("gap_q") <= C.GAP_Q_HIGH)
                & (pl.col("gap").abs() <= C.GAP_CAP))
            top = dc.pick_bottom_eps(band, n_pool=pool.height)
        else:
            top = dc.pick_topk(pool, score_col)
        if not top.height:
            continue
        sigs.append(top.with_columns(pl.lit(d).alias("_signal_date")))
    if not sigs:
        return pl.DataFrame()
    return pl.concat(sigs, how="diagonal_relaxed").drop(["_env"], strict=False)


def attach_f30(signals: pl.DataFrame, daily: pl.DataFrame,
               minutes: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """补 ``f30 = auction_amt_1 / amount``（F30 竞价量能比）。

    ``auction_amt_1`` 取 T+1 首根分钟 bar 的成交额（含 9:25 竞价），
    ``amount`` 是 **T 日**成交额。无分钟线的样本 ``f30`` 为空，
    入场判定会据此放弃——这是数据约束的直接后果，必须在报告里披露。
    """
    if not signals.height:
        return signals
    recs = []
    for r in signals.iter_rows(named=True):
        bd = dl.next_day(r["_signal_date"])
        v = None
        if bd and bd in minutes:
            b = minutes[bd].filter((pl.col("symbol") == r["symbol"])
                                   & (pl.col("mi") == C.MI_OPEN))
            if b.height:
                v = float(b["amount"][0])
        recs.append(v)
    return signals.with_columns(
        pl.Series("auction_amt_1", recs, dtype=pl.Float64)
    ).with_columns(
        pl.when(pl.col("amount") > 0)
        .then(pl.col("auction_amt_1") / pl.col("amount"))
        .otherwise(0.0).alias("f30"))


def prepare_trades(signals: pl.DataFrame, daily: pl.DataFrame,
                   minutes: dict[str, pl.DataFrame],
                   cfg: C.Cfg = None, exit_mode: str = "E2c") -> tuple[pl.DataFrame, pl.DataFrame]:
    """把信号转成"可交易清单"：入场判定 + 成交概率 + 交易路径。

    返回 ``(candidates, dropped)``。``candidates`` 每行是一笔**已通过
    入场判定**的候选（含 ``p_fill / fill_mode / ret_net / exit_date``）。
    """
    cfg = cfg or C.DEFAULT
    if not signals.height:
        return pl.DataFrame(), pl.DataFrame()

    cands, dropped = [], []
    path_cache: dict[tuple[str, str], dict] = {}

    for r in signals.iter_rows(named=True):
        sym = r["symbol"]
        d = r["_signal_date"]
        buy_date = dl.next_day(d)
        dec = dc.entry_decision(r, cfg)
        base = {"signal_date": d, "symbol": sym, "eps": r.get("eps"),
                "gap": r.get("gap"), "score": r.get("score")}
        if dec["action"] != "buy" or buy_date is None:
            dropped.append({**base, "drop_reason": dec["reason"] if buy_date else "无次日"})
            continue

        # auction_vol_1：首根分钟 bar 的成交量（含 9:25 竞价量）
        av = None
        bars_buy = minutes.get(buy_date)
        if bars_buy is not None and bars_buy.height:
            b1 = bars_buy.filter((pl.col("symbol") == sym) & (pl.col("mi") == C.MI_OPEN))
            if b1.height:
                av = float(b1["volume"][0])
        order_vol = (cfg.n_slots and (1.0 / cfg.n_slots) / r["open_1"]) \
            if r.get("open_1") else 0.0
        pf = dc.calc_p_fill(r.get("open_1"), r.get("limit_px_1"), av,
                            order_vol, None, cfg.queue_discount, r.get("low_1"))
        if pf["p_fill"] <= 0 or pf["fill_mode"] == "none":
            dropped.append({**base, "drop_reason": "买不到（p_fill=0）",
                            "p_fill": pf["p_fill"]})
            continue
        if pf["fill_mode"] == "auction" and pf["p_fill"] < cfg.p_fill_min:
            dropped.append({**base, "drop_reason": "成交概率过低",
                            "p_fill": pf["p_fill"]})
            continue

        buy_px = pf["buy_px"] or r["open_1"]
        tr = trade_path(sym, d, buy_date, buy_px, daily, minutes, cfg,
                        exit_mode, path_cache)
        cands.append({**base, **pf, "buy_date": buy_date, "size": dec["size"],
                      **tr})

    cand = pl.DataFrame(_normalize_dates(cands)) if cands else pl.DataFrame()
    drop = pl.DataFrame(dropped, infer_schema_length=None) if dropped else pl.DataFrame()
    return cand, drop


def _normalize_dates(rows: list[dict]) -> list[dict]:
    """把 ``date`` 类字段统一成 ISO 字符串（避免 polars 混合 dtype 报错）。"""
    out = []
    for r in rows:
        out.append({k: (v.isoformat() if isinstance(v, dt.date) else v)
                    for k, v in r.items()})
    return out


def trade_path(sym: str, signal_date: str, buy_date: str, buy_px: float,
               daily: pl.DataFrame, minutes: dict[str, pl.DataFrame],
               cfg: C.Cfg, exit_mode: str,
               cache: dict | None = None) -> dict:
    """单笔交易的状态机路径与净收益（``cache`` 可供跨调用复用）。"""
    key = (sym, buy_date, round(float(buy_px), 4), exit_mode)
    if cache is not None and key in cache:
        return cache[key]
    sd = daily.filter(pl.col("symbol") == sym)
    buy_row = sd.filter(pl.col("date") == dt.date.fromisoformat(buy_date))
    if not buy_row.height:
        out = {"exit_date": buy_date, "exit_reason": "missing_bar",
               "ret_gross": None, "ret_net": None, "hold_days": 0,
               "minute_ok": False, "sell_px": None, "buy_f": None,
               "non_seal_days": 0, "break_cnt": 0, "break_min": 0,
               "grace_recovered": False, "locked_days": 0, "locked_up_days": 0,
               "d0_loss": None}
        if cache is not None:
            cache[key] = out
        return out
    buy_f = float(buy_row["f"][0])
    res = hd.run_holding({"symbol": sym, "buy_date": dt.date.fromisoformat(buy_date),
                          "buy_px": buy_px, "buy_f": buy_f},
                         sd, minutes, cfg, exit_mode)
    gross = lb.calc_trade_return(buy_px * (1 + cfg.buy_slip), buy_f,
                                 float(res["sell_px"]) * (1 - cfg.sell_slip),
                                 float(res["sell_f"]))
    net = gross - (2 * cfg.commission + cfg.stamp)
    out = {**res, "ret_gross": gross, "ret_net": net, "buy_px": buy_px,
           "buy_f": buy_f, "signal_date": signal_date}
    if cache is not None:
        cache[key] = out
    return out


def simulate(cand: pl.DataFrame, cfg: C.Cfg = None,
             fill_tier: str = "expect") -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """R-49 份额逐日模拟。

    返回 ``(opened, dropped_slot, slots)``：

    * ``opened``：实际开仓的笔（含 ``fill_weight``）
    * ``dropped_slot``：份额满被放弃的信号（含事后收益，供 9.8 披露）
    * ``slots``：每日份额占用率时序
    """
    cfg = cfg or C.DEFAULT
    if cand is None or not cand.height:
        return pl.DataFrame(), pl.DataFrame(), pl.DataFrame()

    def _d(v):
        return v if isinstance(v, dt.date) else dt.date.fromisoformat(str(v)[:10])

    c = cand.with_columns([
        pl.col("buy_date").map_elements(_d, return_dtype=pl.Date).alias("_buy"),
        pl.col("exit_date").map_elements(_d, return_dtype=pl.Date).alias("_exit"),
    ]).sort(["_buy", "eps"])

    holds: list[dict] = []
    opened, dropped, slots = [], [], []
    for buy_d, grp in c.group_by("_buy", maintain_order=True):
        bd = buy_d[0] if isinstance(buy_d, tuple) else buy_d
        # 释放份额：平仓日在买入日之前的持仓
        holds = [h for h in holds if h["_exit"] > bd]
        free = max(cfg.n_slots - len(holds), 0)
        day_opened = 0
        for r in grp.sort("eps", nulls_last=True).iter_rows(named=True):
            if free <= 0:
                dropped.append({**r, "drop_reason": "份额不足"})
                continue
            p = float(r["p_fill"])
            w = {"upper": 1.0, "lower": (1.0 if p >= 1.0 else 0.0)}.get(fill_tier, p)
            row = {**r, "fill_weight": w}
            opened.append(row)
            if w > 0:
                holds.append({"_exit": r["_exit"], "symbol": r["symbol"]})
                free -= 1
                day_opened += 1
        # 占用率取**当日全部开仓之后**的状态，取买入前快照会恒为 0。
        # 平仓日就是买入日（hold_days=0，如 data_end）的持仓不占份额。
        live = sum(1 for h in holds if h["_exit"] > bd)
        slots.append({"date": bd, "持仓数": live,
                      "当日开仓数": day_opened,
                      "占用率": live / cfg.n_slots})

    o = pl.DataFrame(opened, infer_schema_length=None) if opened else pl.DataFrame()
    dr = pl.DataFrame(dropped, infer_schema_length=None) if dropped else pl.DataFrame()
    sl = pl.DataFrame(slots) if slots else pl.DataFrame()
    return o, dr, sl


def summarize(opened: pl.DataFrame, cfg: C.Cfg,
              dropped: pl.DataFrame | None = None,
              weights_col: str = "fill_weight") -> dict:
    """§9.3/§9.4 核心指标（``net`` 为成本后每笔期望）。"""
    if opened is None or not opened.height:
        return {"笔数": 0}
    t = opened.filter(pl.col("ret_net").is_not_null())
    if not t.height:
        return {"笔数": 0}
    w = t[weights_col].to_numpy().astype(float) if weights_col in t.columns else np.ones(t.height)
    r = t["ret_net"].to_numpy().astype(float)
    hold = t["hold_days"].to_numpy().astype(float)
    used = w > 0
    capital_days = float((hold[used] * w[used] * C.SLOT_NOTIONAL).sum())
    ann = float((r[used] * w[used]).sum() / capital_days * 242) if capital_days > 0 else None
    # 同口径的等权年化：分母一致，仅分子去掉成交权重。
    # 不能用 mean(r)/mean(hold)*242 去比——那个是"单笔满仓"口径，
    # 而资金加权用的是 5 份资金（SLOT_NOTIONAL=1/5），两者天然差 N 倍（G12）。
    ann_eq = float(r[used].sum() / capital_days * 242) if capital_days > 0 else None
    return {
        "笔数": int(used.sum()),
        "net均值%": float(r[used].mean() * 100),
        "net中位数%": float(np.median(r[used]) * 100),
        "毛收益均值%": float(t["ret_gross"].to_numpy()[used].mean() * 100),
        "胜率%": float((r[used] > 0).mean() * 100),
        "盈亏比": _pl_ratio(r[used]),
        "平均持有天数": float(hold[used].mean()),
        "持有天数中位数": float(np.median(hold[used])),
        "资金加权年化%": ann * 100 if ann is not None else None,
        "等权年化%": ann_eq * 100 if ann_eq is not None else None,
        "平均p_fill": float(t["p_fill"].to_numpy()[used].mean()),
        "成交失败信号数": int((w <= 0).sum()),
        "放弃信号数": int(dropped.height) if dropped is not None and dropped.height else 0,
        "LOCKED天数": int(t["locked_days"].sum()) if "locked_days" in t.columns else 0,
        "LOCKED_UP天数": int(t["locked_up_days"].sum()) if "locked_up_days" in t.columns else 0,
        "分钟线不完整笔数": int((~t["minute_ok"]).sum()) if "minute_ok" in t.columns else 0,
    }


def _pl_ratio(r: np.ndarray) -> float:
    win, loss = r[r > 0], r[r < 0]
    if not loss.size:
        return float("inf") if win.size else 0.0
    return float(win.mean() / abs(loss.mean())) if win.size else 0.0


def mc_distribution(trades: pl.DataFrame, n_mc: int = C.MC_DRAWS,
                    seed: int = 0) -> dict:
    """R-58 期望档：按 ``p_fill`` 抽 ``n_mc`` 次，返回 net 的均值/5%/95% 分位。"""
    if trades is None or not trades.height:
        return {}
    t = trades.filter(pl.col("ret_net").is_not_null())
    if not t.height:
        return {}
    rng = np.random.default_rng(seed)
    p = t["p_fill"].to_numpy().astype(float)
    r = t["ret_net"].to_numpy().astype(float)
    sims = np.full(n_mc, np.nan)
    for i in range(n_mc):
        hit = rng.random(p.shape) < p
        if hit.any():
            # 每次抽样只在"这次成交了的票"上取平均，口径与 ``summarize`` 的
            # net均值% 一致。若改用资金加权，p_fill 全为 1 时也会与上界档
            # 不一致（权重按持有天数摊，持有 0 天的票被摊掉）。
            sims[i] = r[hit].mean()
    sims = sims[~np.isnan(sims)]
    if not sims.size:
        return {}
    return {"均值%": float(sims.mean() * 100),
            "5%分位%": float(np.percentile(sims, 5) * 100),
            "95%分位%": float(np.percentile(sims, 95) * 100),
            "样本笔数": int(t.height)}


def three_tiers(cand: pl.DataFrame, cfg: C.Cfg = None,
                n_mc: int = C.MC_DRAWS) -> pl.DataFrame:
    """R-58 三档成交假设并列（G23）。"""
    cfg = cfg or C.DEFAULT
    if cand is None or not cand.height:
        return pl.DataFrame()
    rows = []
    for tier, key in (("上界（全成交）", "upper"), ("下界（一字全放弃）", "lower")):
        o, _d, _s = simulate(cand, cfg, key)
        s = summarize(o, cfg)
        rows.append({"档位": tier, "笔数": s.get("笔数", 0),
                     "net均值%": s.get("net均值%"),
                     "资金加权年化%": s.get("资金加权年化%")})
    o, _d, _s = simulate(cand, cfg, "expect")
    mc = mc_distribution(o, n_mc)
    s = summarize(o, cfg)
    rows.append({"档位": "期望（MC均值）", "笔数": s.get("笔数", 0),
                 "net均值%": mc.get("均值%"),
                 "资金加权年化%": s.get("资金加权年化%"),
                 "MC5%分位%": mc.get("5%分位%"),
                 "MC95%分位%": mc.get("95%分位%")})
    out = pl.DataFrame(rows, infer_schema_length=None)
    hi = out.filter(pl.col("档位").str.starts_with("上界"))["net均值%"]
    lo = out.filter(pl.col("档位").str.starts_with("下界"))["net均值%"]
    hi = hi[0] if hi.len() and hi[0] is not None else None
    lo = lo[0] if lo.len() and lo[0] is not None else None
    return out.with_columns(pl.lit(
        (hi - lo) if (hi is not None and lo is not None) else None).alias("上界-下界差%"))
