# -*- coding: utf-8 -*-
"""【核心】持仓状态机（§7.3）：10:00 封板门槛 + 炸板 10 分钟宽限。

时间轴（R-36）
--------------
T 选股，T+1 买入（D0，**当日不可卖**），T+2 起每日 10:00 判定。

每个判定日的顺序（不得调换）
----------------------------
Step 1 可卖性：停牌 → ``LOCKED``；``P10 <= DN`` → ``LOCKED``；
       ``HD_非封板 >= MAX_HOLD`` → 涨停封死则 ``LOCKED_UP`` 否则 ``SELL``。
Step 2 ``P10 < UP`` → ``SELL``；否则进 Step 3。
Step 3 炸板宽限：``t_deadline = min(t_break+GRACE_MIN, 14:50, 15:00,
       t_break+max(BREAK_MAX_MIN-break_min,0))``；回封则 ``break_cnt += 1``；
       宽限届满未回封 → ``SELL @ t_deadline 收盘价``。

**R-39 的关键实现点**：``break_cnt`` 必须在**回封之后**才加 1。若在炸板瞬间加，
第一次炸板就会触发"2 次上限"，宽限期等于没有。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import config as C

# 炸板/回封判定口径
#   break   : bar.low  < UP  —— 有任何一笔成交在涨停价之下，即视为开板
#   reseal  : bar.close >= UP - eps —— 该分钟收在涨停价，视为回封
# 不对称是有意的：开板看是否被打破，回封看是否真的封住（更保守）。


def _bars(bars: pl.DataFrame | None) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                              np.ndarray, np.ndarray]:
    """提取 (mi, open, high, low, close) numpy 数组。"""
    if bars is None or not bars.height:
        z = np.empty(0)
        return z.astype(np.int32), z, z, z, z
    b = bars.sort("mi")
    return (b["mi"].to_numpy(), b["open"].to_numpy(), b["high"].to_numpy(),
            b["low"].to_numpy(), b["close"].to_numpy())


def price_at(bars: pl.DataFrame | None, mi: int) -> float | None:
    """取 ``mi`` 那一分钟（含）之前最后一根 bar 的收盘价。"""
    if bars is None or not bars.height:
        return None
    sub = bars.filter(pl.col("mi") <= mi).sort("mi")
    if not sub.height:
        return None
    return float(sub["close"][-1])


def bars_after(bars: pl.DataFrame | None, mi: int) -> pl.DataFrame:
    """``mi`` 之后的 bar（不含 ``mi`` 本身）。"""
    if bars is None or not bars.height:
        return bars if bars is not None else pl.DataFrame()
    return bars.filter(pl.col("mi") > mi).sort("mi")


def scan_breaks(bars: pl.DataFrame | None, limit_px: float,
                t_start: int = C.MI_1000) -> list[dict]:
    """扫描 ``t_start`` 之后的炸板事件。

    返回 ``[{t_start, t_end, min_px, recovered, close_end}]``，
    ``t_end`` 为回封时点或 ``None``（未回封）。
    """
    mi, _o, _h, low, close = _bars(bars if bars is not None else None)
    if not len(mi):
        return []
    up = limit_px - C.PRICE_EPS
    idx = np.where(mi > t_start)[0]
    events: list[dict] = []
    in_break = False
    cur: dict | None = None
    for i in idx:
        broke = low[i] < up
        if broke and not in_break:
            in_break = True
            cur = {"t_start": int(mi[i]), "t_end": None, "min_px": float(low[i]),
                   "recovered": False, "close_end": float(close[i])}
        elif broke and in_break and cur is not None:
            cur["min_px"] = min(cur["min_px"], float(low[i]))
            cur["close_end"] = float(close[i])
        if in_break and close[i] >= up:
            cur["t_end"] = int(mi[i])
            cur["recovered"] = True
            cur["close_end"] = float(close[i])
            events.append(cur)
            in_break, cur = False, None
    if in_break and cur is not None:
        events.append(cur)
    return events


def grace_decision(events: list[dict], cfg: C.Cfg = None,
                   limit_px: float = None, bars: pl.DataFrame | None = None,
                   limit_down_px: float | None = None) -> dict:
    """按 ``GRACE_MIN`` / ``BREAK_MAX_CNT`` / ``BREAK_MAX_MIN`` 判定。

    返回 ``{action, sell_mi, reason, break_cnt, break_min, grace_recovered}``。
    """
    cfg = cfg or C.DEFAULT
    if not events:
        return {"action": "HOLD", "sell_mi": None, "reason": "sealed_all_day",
                "break_cnt": 0, "break_min": 0, "grace_recovered": False}

    break_cnt, break_min = 0, 0
    for ev in events:
        t0 = ev["t_start"]
        if limit_down_px is not None and ev["min_px"] <= limit_down_px + C.LIMIT_EPS:
            return {"action": "LOCKED", "sell_mi": t0, "reason": "limit_down",
                    "break_cnt": break_cnt, "break_min": break_min,
                    "grace_recovered": False}
        # R-52：14:50 之后炸板不给宽限，直接按该分钟价卖出
        if t0 >= cfg.tail_mi:
            return {"action": "SELL", "sell_mi": t0, "reason": "late_break",
                    "break_cnt": break_cnt, "break_min": break_min,
                    "grace_recovered": False}
        # 累计时长已达上限 → 本次不再给宽限
        if break_min >= cfg.break_max_min:
            return {"action": "SELL", "sell_mi": t0, "reason": "break_min_limit",
                    "break_cnt": break_cnt, "break_min": break_min,
                    "grace_recovered": False}

        t_deadline = min(t0 + cfg.grace_min,
                         cfg.tail_mi,
                         C.MI_CLOSE,
                         t0 + max(cfg.break_max_min - break_min, 0))
        if ev["recovered"] and ev["t_end"] is not None and ev["t_end"] <= t_deadline:
            # 宽限内回封 → break_cnt 此刻才 +1（R-39）
            break_cnt += 1
            break_min += ev["t_end"] - t0
            if break_cnt >= cfg.break_max_cnt:
                return {"action": "SELL", "sell_mi": ev["t_end"],
                        "reason": "break_cnt_limit", "break_cnt": break_cnt,
                        "break_min": break_min, "grace_recovered": True}
            continue
        # 宽限届满仍未回封
        return {"action": "SELL", "sell_mi": t_deadline,
                "reason": "broke_beyond_grace", "break_cnt": break_cnt,
                "break_min": break_min, "grace_recovered": False}

    return {"action": "HOLD", "sell_mi": None, "reason": "sealed_all_day",
            "break_cnt": break_cnt, "break_min": break_min,
            "grace_recovered": break_cnt > 0}


def hold_step(pos: dict, bars_d: pl.DataFrame | None, limit_px: float,
              limit_down_px: float, cfg: C.Cfg = None,
              suspended: bool = False,
              mode: str = "E2c") -> dict:
    """单日 10:00 判定（§7.3.3 的 ``hold_step``）。

    ``pos``: ``{symbol, buy_date, buy_px, buy_f, non_seal_days,
               pre_sealed, hold_days}``

    返回 ``{action, sell_px, sell_mi, reason, non_seal_days,
             break_cnt, break_min, grace_recovered}``。
    ``action ∈ {HOLD, SELL, LOCKED, LOCKED_UP}``。
    """
    cfg = cfg or C.DEFAULT
    judge_mi = C.MI_1455 if mode == "E2" else cfg.judge_mi

    out = {"action": "HOLD", "sell_px": None, "sell_mi": None, "reason": "",
           "non_seal_days": pos.get("non_seal_days", 0),
           "break_cnt": pos.get("break_cnt", 0),
           "break_min": pos.get("break_min", 0),
           "grace_recovered": False}

    # Step 1 可卖性
    if suspended or bars_d is None or not bars_d.height:
        out.update(action="LOCKED", reason="suspended")
        return out
    p_judge = price_at(bars_d, judge_mi)
    if p_judge is None:
        out.update(action="LOCKED", reason="suspended")
        return out
    if p_judge <= limit_down_px + C.LIMIT_EPS:
        out.update(action="LOCKED", reason="limit_down", sell_mi=judge_mi)
        return out

    # MAX_HOLD：昨日收盘封板则不计入（R-50 连板豁免）
    pre_sealed = bool(pos.get("pre_sealed"))
    nsd = out["non_seal_days"] + (0 if (pre_sealed and cfg.exempt_sealed) else 1)
    out["non_seal_days"] = nsd
    if nsd >= cfg.max_hold:
        if p_judge >= limit_px - C.PRICE_EPS:
            out.update(action="LOCKED_UP", reason="max_hold_locked_up",
                       sell_mi=judge_mi)
        else:
            out.update(action="SELL", reason="max_hold", sell_px=p_judge,
                       sell_mi=judge_mi)
        return out

    # Step 2 10:00 封板门槛
    if p_judge < limit_px - C.PRICE_EPS:
        out.update(action="SELL", reason="not_sealed_1000", sell_px=p_judge,
                   sell_mi=judge_mi)
        return out

    # Step 3 炸板监控
    if mode == "E2a":
        # 无炸板保护：10:00 封住即持有到次日
        out.update(action="HOLD", reason="sealed_all_day")
        return out

    events = scan_breaks(bars_d, limit_px, t_start=judge_mi)
    if mode == "E2b":
        if not events:
            out.update(action="HOLD", reason="sealed_all_day")
            return out
        ev = events[0]
        if ev["min_px"] <= limit_down_px + C.LIMIT_EPS:
            out.update(action="LOCKED", reason="limit_down", sell_mi=ev["t_start"])
            return out
        out.update(action="SELL", reason="broke_immediate",
                   sell_mi=ev["t_start"],
                   sell_px=price_at(bars_d, ev["t_start"]),
                   break_cnt=1)
        return out

    dec = grace_decision(events, cfg, limit_px, bars_d, limit_down_px)
    out.update(action=dec["action"], reason=dec["reason"],
               break_cnt=out["break_cnt"] + dec["break_cnt"],
               break_min=out["break_min"] + dec["break_min"],
               grace_recovered=dec["grace_recovered"])
    if dec["action"] == "SELL":
        out["sell_mi"] = dec["sell_mi"]
        out["sell_px"] = price_at(bars_d, dec["sell_mi"])
    elif dec["action"] == "LOCKED":
        out["sell_mi"] = dec["sell_mi"]
    return out


def _minute_lookup(minutes: dict, d) -> pl.DataFrame | None:
    """分钟线字典按 ISO 字符串存键；这里兼容 ``date`` / ``str`` 两种查法。"""
    if not minutes:
        return None
    if d in minutes:
        return minutes[d]
    k = d.isoformat() if hasattr(d, "isoformat") else str(d)
    return minutes.get(k)


def run_holding(trade: dict, daily: pl.DataFrame, minutes: dict,
                cfg: C.Cfg = None, mode: str = "E2c") -> dict:
    """逐笔滚动状态机（§12.1 ``run_holding``）。

    ``trade``: ``{symbol, buy_date, buy_px, buy_f, hold_to?}``
    ``daily``: 该 symbol 的日线面板（含 ``date, limit_px, limit_down_px,
              is_sealed, raw_close, f``）
    ``minutes``: ``{date: bars}``；缺失的日期由调用方标记为不可用

    返回 ``{exit_date, exit_reason, sell_px, sell_f, hold_days,
             non_seal_days, break_cnt, break_min, grace_recovered,
             locked_days, locked_up_days, d0_loss, minute_ok}``。
    """
    cfg = cfg or C.DEFAULT
    sym = trade["symbol"]
    buy_date = trade["buy_date"]
    dd = daily.filter(pl.col("symbol") == sym).sort("date")
    dates = dd["date"].to_list()
    if buy_date not in dates:
        raise ValueError(f"{sym} 买入日 {buy_date} 不在日线面板内")
    i0 = dates.index(buy_date)
    rec = {r["date"]: r for r in dd.iter_rows(named=True)}
    buy_f = float(trade["buy_f"])
    buy_px = float(trade["buy_px"])

    # E0/E0p/E1/E3：固定规则，不需要分钟线
    if mode in ("E0", "E0p", "E1", "E3"):
        r = _fixed_exit(trade, dd, dates, i0, mode)
        r["minute_ok"] = True
        return r

    pos = {"symbol": sym, "buy_date": buy_date, "buy_px": buy_px,
           "buy_f": buy_f, "non_seal_days": 0,
           "pre_sealed": bool(rec[buy_date]["is_sealed"]),
           "break_cnt": 0, "break_min": 0}

    locked_days = locked_up_days = 0
    d0_loss = None
    # D0 不可卖（R-36/G11b）：T+1 买入当日不作为判定日
    d0 = rec.get(buy_date)
    if d0 is not None and d0["raw_close"] < d0["limit_px"] - C.PRICE_EPS:
        d0_loss = (d0["raw_close"] * d0["f"] / (buy_px * buy_f) - 1
                   if d0["f"] else None)

    minute_ok = True
    i = i0 + 1
    while i < len(dates):
        d = dates[i]
        row = rec[d]
        bars = _minute_lookup(minutes, d)
        if bars is not None and bars.height:
            bars = bars.filter(pl.col("symbol") == sym)
        # 分钟线在该日整体不可得 → 口径降级，标记后按 LOCKED 处理会失真，
        # 因此直接终止并标记 minute_ok=False（回测须按可用窗口统计）
        if bars is None or not bars.height:
            minute_ok = False
            break
        step = hold_step(pos, bars, float(row["limit_px"]),
                         float(row["limit_down_px"]), cfg, mode=mode)
        pos["non_seal_days"] = step["non_seal_days"]
        pos["break_cnt"] = step["break_cnt"]
        pos["break_min"] = step["break_min"]
        pos["pre_sealed"] = bool(row["is_sealed"])

        if step["action"] == "LOCKED":
            locked_days += 1
            i += 1
            continue
        if step["action"] == "LOCKED_UP":
            locked_up_days += 1
            i += 1
            continue
        if step["action"] == "SELL":
            sell_px = step["sell_px"]
            if sell_px is None:
                sell_px = float(row["raw_close"])
            return {"exit_date": d, "exit_reason": step["reason"],
                    "sell_px": sell_px, "sell_f": float(row["f"]),
                    "hold_days": i - i0, "non_seal_days": pos["non_seal_days"],
                    "break_cnt": pos["break_cnt"], "break_min": pos["break_min"],
                    "grace_recovered": step["grace_recovered"],
                    "locked_days": locked_days, "locked_up_days": locked_up_days,
                    "d0_loss": d0_loss, "minute_ok": minute_ok}
        i += 1

    # 数据到期仍未卖出：按最后一个可用日的收盘价平仓（标记）
    last = dates[min(i, len(dates) - 1)]
    row = rec[last]
    return {"exit_date": last, "exit_reason": "data_end",
            "sell_px": float(row["raw_close"]), "sell_f": float(row["f"]),
            "hold_days": min(i, len(dates) - 1) - i0,
            "non_seal_days": pos["non_seal_days"],
            "break_cnt": pos["break_cnt"], "break_min": pos["break_min"],
            "grace_recovered": False, "locked_days": locked_days,
            "locked_up_days": locked_up_days, "d0_loss": d0_loss,
            "minute_ok": minute_ok}


def _fixed_exit(trade: dict, dd: pl.DataFrame, dates: list, i0: int,
                mode: str) -> dict:
    """E0（``close_2``）/ E0'（``close_1``）/ E1（``open_2``）/ E3（首次非涨停）。"""
    base = {"break_cnt": 0, "break_min": 0, "grace_recovered": False,
            "locked_days": 0, "locked_up_days": 0, "d0_loss": None,
            "non_seal_days": 0}
    if mode == "E3":
        for j in range(i0 + 1, len(dates)):
            r = dd.row(j, named=True)
            if not r["is_sealed"]:
                return {**base, "exit_date": r["date"], "exit_reason": "E3_non_seal",
                        "sell_px": float(r["raw_close"]), "sell_f": float(r["f"]),
                        "hold_days": j - i0}
        j = len(dates) - 1
        r = dd.row(j, named=True)
        return {**base, "exit_date": r["date"], "exit_reason": "data_end",
                "sell_px": float(r["raw_close"]), "sell_f": float(r["f"]),
                "hold_days": j - i0}

    off = {"E0p": 1, "E0": 2, "E1": 2}[mode]
    j = min(i0 + off, len(dates) - 1)
    r = dd.row(j, named=True)
    px = float(r["raw_open"] if mode == "E1" else r["raw_close"])
    reason = {"E0p": "E0p_close_1", "E0": "E0_close_2", "E1": "E1_open_2"}[mode]
    return {**base, "exit_date": r["date"], "exit_reason": reason,
            "sell_px": px, "sell_f": float(r["f"]), "hold_days": j - i0}
