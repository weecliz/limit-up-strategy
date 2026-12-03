# -*- coding: utf-8 -*-
"""出场规则 A/B（§9.5）：E0 / E0' / E1 / E2 / E2a / E2b / E2c / E3。

| 版本 | 规则 | 可交易 |
| ---- | ---- | ------ |
| E0   | 固定 ``close_2``（T+2 收盘）**基准（R-46）** | 是 |
| E0'  | 固定 ``close_1``（T+1 收盘，违反 T+1 交割） | **否** |
| E1   | 固定 ``open_2``（T+2 开盘） | 是 |
| E2   | 14:55 条件持有（旧版） | 是 |
| E2a  | 10:00 门槛，无炸板保护 | 是 |
| E2b  | 10:00 + 炸板立即卖 | 是 |
| E2c  | 10:00 + 炸板 10 分钟宽限 + 累计上限（默认） | 是 |
| E3   | 无条件持有至首次非涨停 | 是 |

关键判据（§9.5）：
  1. E2c 相对 E0 的增量必须来自**右尾延长**，而不是只少卖亏损票；
  2. E2c vs E2b 量化宽限期净价值；E2b vs E2a 量化炸板保护；
  3. E2a vs E2 量化"判定时点从 14:55 提前到 10:00"。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import config as C
from . import backtest as bt


def compare_exits(cand: pl.DataFrame, daily: pl.DataFrame,
                  minutes: dict[str, pl.DataFrame],
                  cfg: C.Cfg = None,
                  modes: tuple[str, ...] = C.EXIT_MODES) -> pl.DataFrame:
    """对同一批候选逐一出场规则重算 ``ret_net``，返回对比表。"""
    cfg = cfg or C.DEFAULT
    if cand is None or not cand.height:
        return pl.DataFrame()
    rows = []
    cache: dict = {}
    for mode in modes:
        recs = []
        for r in cand.iter_rows(named=True):
            tr = bt.trade_path(r["symbol"], str(r["signal_date"]),
                               str(r["buy_date"]), float(r["buy_px"]),
                               daily, minutes, cfg, mode, cache)
            recs.append({**tr, "symbol": r["symbol"], "p_fill": r["p_fill"],
                         "size": r.get("size", 1.0)})
        t = pl.DataFrame(bt._normalize_dates(recs), infer_schema_length=None)
        t = t.filter(pl.col("ret_net").is_not_null())
        if not t.height:
            rows.append({"版本": mode, "说明": C.EXIT_LABELS[mode], "笔数": 0})
            continue
        r_net = t["ret_net"].to_numpy()
        hold = t["hold_days"].to_numpy().astype(float)
        cap = max((hold * C.SLOT_NOTIONAL).sum(), 1e-9)
        rows.append({
            "版本": mode,
            "说明": C.EXIT_LABELS[mode],
            "可交易": "否" if mode == "E0p" else "是",
            "笔数": t.height,
            "net均值%": float(r_net.mean() * 100),
            "胜率%": float((r_net > 0).mean() * 100),
            "平均持有天数": float(hold.mean()),
            "资金加权年化%": float(r_net.sum() / cap * 242 * 100),
            "右尾贡献%": _tail_contrib(r_net, 0.05),
            "上四分位均值%": float(np.percentile(r_net, 75) * 100),
            "下四分位均值%": float(np.percentile(r_net, 25) * 100),
        })
    out = pl.DataFrame(rows, infer_schema_length=None)
    base = out.filter((pl.col("版本") == "E0") & (pl.col("笔数") > 0))
    if base.height:
        b = float(base["net均值%"][0])
        out = out.with_columns(
            (pl.col("net均值%") - b).alias("相对E0增量%"))
    return out


def _tail_contrib(r: np.ndarray, pct: float) -> float | None:
    """前 ``pct`` 笔数的收益占总收益比例（右尾贡献）。"""
    if r.size < 2:
        return None
    k = max(int(round(r.size * pct)), 1)
    top = np.sort(r)[-k:]
    tot = r.sum()
    if abs(tot) < 1e-12:
        return None
    return float(top.sum() / tot * 100)


def sell_fly_rate(trades: pl.DataFrame, daily: pl.DataFrame,
                  kind: str = "A") -> dict:
    """卖飞率（R-43）。

    ``kind='A'``：10:00 未封板卖出（``not_sealed_1000``），但当日收盘封板。
    ``kind='B'``：宽限届满卖出（``broke_beyond_grace``），但当日收盘封板。
    """
    if trades is None or not trades.height:
        return {"卖飞率%": None, "笔数": 0}
    reason = {"A": "not_sealed_1000", "B": "broke_beyond_grace"}[kind]
    sub = trades.filter(pl.col("exit_reason") == reason)
    if not sub.height:
        return {"卖飞率%": None, "卖飞笔数": 0, "分母笔数": 0}
    sealed = (daily.select(["symbol", "date", "is_sealed"])
              .with_columns(pl.col("date").cast(pl.Utf8).alias("_ds")))
    j = (sub.with_columns(pl.col("exit_date").cast(pl.Utf8).alias("_ds"))
         .join(sealed.select(["symbol", "_ds", "is_sealed"]),
               on=["symbol", "_ds"], how="left"))
    n = j.height
    fly = int(j["is_sealed"].fill_null(False).sum())
    return {"卖飞率%": fly / n * 100 if n else None,
            "卖飞笔数": fly, "分母笔数": n}


def break_type_split(trades: pl.DataFrame) -> pl.DataFrame:
    """洗盘型 vs 出货型（§9.5 / G9f）。

    洗盘型 = 炸板后 ``GRACE_MIN`` 内回封（``grace_recovered=True`` 且最终持有）
             或宽限内回封后继续持有；
    出货型 = 宽限内未回封（``broke_beyond_grace``）。
    """
    if trades is None or not trades.height:
        return pl.DataFrame()
    t = trades.filter(pl.col("ret_net").is_not_null())
    if not t.height:
        return pl.DataFrame()
    rows = []
    broke = t.filter(pl.col("exit_reason") == "broke_beyond_grace")
    groups = {
        "洗盘型（宽限内回封）": t.filter(pl.col("grace_recovered")),
        "出货型（宽限未回封）": broke,
        "无炸板": t.filter((pl.col("break_cnt") == 0)
                          & (pl.col("exit_reason") != "broke_beyond_grace")),
    }
    # 兜底分组：炸过板但既未在宽限内回封、也不是宽限出场（例如次日
    # 才跌破 10:00 门槛、或持有到窗口末尾 data_end）。漏掉这组会让
    # 三组笔数之和小于 opened 笔数（G9f 会暴露）。
    parts = [g.select(["symbol", "buy_date"]) for g in groups.values() if g.height]
    assigned = (pl.concat(parts).unique() if parts
                else pl.DataFrame(schema={"symbol": pl.Utf8,
                                          "buy_date": t["buy_date"].dtype}))
    other = t.join(assigned, on=["symbol", "buy_date"], how="anti")
    if other.height:
        groups["其他（炸板但非宽限出场）"] = other
    tot = float(t["ret_net"].sum())
    for name, g in groups.items():
        if not g.height:
            rows.append({"分型": name, "笔数": 0, "平均收益%": None,
                         "对总收益贡献%": None})
            continue
        s = float(g["ret_net"].sum())
        rows.append({"分型": name, "笔数": g.height,
                     "平均收益%": float(g["ret_net"].mean() * 100),
                     "对总收益贡献%": (s / tot * 100) if abs(tot) > 1e-12 else None})
    return pl.DataFrame(rows, infer_schema_length=None)


def grace_recovery_rate(trades: pl.DataFrame) -> dict:
    """宽限回封率 = 炸板后 10 分钟内回封次数 / 总炸板次数（§9.4）。"""
    if trades is None or not trades.height:
        return {"宽限回封率%": None}
    t = trades.filter(pl.col("break_cnt").is_not_null())
    total_breaks = int(t["break_cnt"].sum()) + int(
        (t["exit_reason"] == "broke_beyond_grace").sum())
    rec = int(t.filter(pl.col("grace_recovered"))["break_cnt"].sum())
    return {"宽限回封率%": rec / total_breaks * 100 if total_breaks else None,
            "回封次数": rec, "总炸板次数": total_breaks}


def param_sensitivity(cand: pl.DataFrame, daily: pl.DataFrame,
                      minutes: dict[str, pl.DataFrame],
                      grace_grid=(5, 10, 15),
                      cnt_grid=(1, 2, 3)) -> pl.DataFrame:
    """G9e：``GRACE_MIN × BREAK_MAX_CNT`` 敏感性（§9.5 要求 6 格平滑）。"""
    if cand is None or not cand.height:
        return pl.DataFrame()
    rows = []
    for gm in grace_grid:
        for cnt in cnt_grid:
            cfg = C.DEFAULT.replace(grace_min=gm, break_max_cnt=cnt)
            t = _recompute(cand, daily, minutes, cfg)
            if not t.height:
                rows.append({"宽限分钟": gm, "炸板次数上限": cnt, "笔数": 0})
                continue
            rows.append({"宽限分钟": gm, "炸板次数上限": cnt, "笔数": t.height,
                         "net均值%": float(t["ret_net"].mean() * 100)})
    return pl.DataFrame(rows, infer_schema_length=None)


def max_hold_sensitivity(cand: pl.DataFrame, daily: pl.DataFrame,
                         minutes: dict[str, pl.DataFrame],
                         grid=(5, 10, 15)) -> pl.DataFrame:
    """G10：``MAX_HOLD`` 敏感性。"""
    if cand is None or not cand.height:
        return pl.DataFrame()
    rows = []
    for mh in grid:
        cfg = C.DEFAULT.replace(max_hold=mh)
        t = _recompute(cand, daily, minutes, cfg)
        rows.append({"MAX_HOLD": mh, "笔数": t.height,
                     "net均值%": float(t["ret_net"].mean() * 100) if t.height else None})
    return pl.DataFrame(rows, infer_schema_length=None)


def _recompute(cand: pl.DataFrame, daily: pl.DataFrame,
               minutes: dict[str, pl.DataFrame], cfg: C.Cfg) -> pl.DataFrame:
    recs = []
    for r in cand.iter_rows(named=True):
        tr = bt.trade_path(r["symbol"], str(r["signal_date"]), str(r["buy_date"]),
                           float(r["buy_px"]), daily, minutes, cfg, "E2c")
        recs.append({**tr, "symbol": r["symbol"]})
    t = pl.DataFrame(bt._normalize_dates(recs), infer_schema_length=None)
    return t.filter(pl.col("ret_net").is_not_null()) if t.height else t
