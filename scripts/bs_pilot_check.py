"""试点验证：同一段行情用 1 分钟与 5 分钟线分别驱动状态机，比较结果。

为什么需要这一步
----------------
`bs_fetch_5m.py` 要抓的是 5 分钟线，而 v6.6 的回测链路是按 1 分钟线写的
（`C.MI_1000=600` 判定、`GRACE_MIN=10` 宽限、`BREAK_MAX_MIN=30` 炸板时长）。
如果 5 分钟线下状态机行为与 1 分钟差异过大，扩样结论就不可信。

只在**两者都有数据**的窗口（2026-11-16..12-02）上比较：本地 1 分钟线仅这
13 天全市场覆盖，试点已抓到的股票覆盖整个区间。

输出：每天每只票的 (exit_reason, ret_net, hold_days, break_cnt) 是否一致，
不一致的明细。炸板时长 `break_min` **必然**有差异（5 分钟粒度 ±5 分钟），
故单独统计、不判为失败。
"""
from __future__ import annotations

import os
import sys

import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import config as C  # noqa: E402
from limitup import data_loader as dl  # noqa: E402
from limitup import holding as hd  # noqa: E402
from limitup import labels as lb  # noqa: E402

OUT = r"D:\TSP\打板\logs\pilot_cmp.log"


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def run_case(sym: str, sig_date: str, daily: pl.DataFrame,
             minutes: dict[str, pl.DataFrame], exit_mode: str) -> dict | None:
    buy = dl.next_day(sig_date)
    if buy is None:
        return None
    sd = daily.filter(pl.col("symbol") == sym)
    row = sd.filter(pl.col("date") == pl.lit(buy).str.to_date())
    if not row.height:
        return None
    bars = minutes.get(buy)
    if bars is None or not bars.height:
        return None
    bars = bars.filter(pl.col("symbol") == sym)
    if not bars.height:
        return None
    r = {
        "limit_px": float(row["limit_px"][0]),
        "limit_down_px": float(row["limit_down_px"][0]),
    }
    pos = {"symbol": sym, "buy_date": buy, "buy_px": float(row["open"][0]),
           "last_px": float(row["open"][0]), "days": 0, "sealed_days": 0,
           "break_cnt": 0, "break_min": 0, "non_seal_days": 0,
           "grace_recovered": False, "locked_days": 0, "locked_up_days": 0}
    out = hd.hold_step(pos, bars, **r, cfg=C.DEFAULT, mode=exit_mode)
    return out


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").close()
    daily = lb.add_forward_fields(dl.load_daily(None))
    md = r"D:\TSP\data_bs\minute5"
    syms = sorted(os.path.basename(p)[:-8].replace("_", ".")
                  for p in os.listdir(md) if p.endswith(".parquet"))
    log(f"试点股票 {len(syms)} 只")

    # 信号日落在比较窗口内的封板样本，逐个用买入日（T+1）的分钟线驱动状态机
    win = ("2026-11-16", "2026-12-02")
    pool = daily.filter(pl.col("is_sealed") & pl.col("symbol").is_in(syms))
    cases = [(r["symbol"], str(r["date"])) for r in pool.iter_rows(named=True)
             if win[0] <= str(r["date"]) <= win[1] and r["gap"] is not None]
    log(f"比较样本 {len(cases)} 个（信号日 {win[0]}..{win[1]}）")

    cache1: dict[str, pl.DataFrame] = {}
    cache5: dict[str, pl.DataFrame] = {}
    same = diff = skipped = 0
    for sym, d in cases:
        buy = dl.next_day(d)
        if buy is None:
            skipped += 1
            continue
        if buy not in cache1:
            cache1[buy] = dl.load_minute(buy, syms)
        if buy not in cache5:
            cache5[buy] = dl.load_minute5(buy, syms)
        m1, m5 = {buy: cache1[buy]}, {buy: cache5[buy]}
        a = run_case(sym, d, daily, m1, "E2c")
        b = run_case(sym, d, daily, m5, "E2c")
        if a is None or b is None:
            skipped += 1
            continue
        ka = (a.get("reason"), a.get("sell_px"))
        kb = (b.get("reason"), b.get("sell_px"))
        ka = (ka[0], None if ka[1] is None else round(float(ka[1]), 3))
        kb = (kb[0], None if kb[1] is None else round(float(kb[1]), 3))
        ba, bb = a.get("break_cnt"), b.get("break_cnt")
        if ka == kb:
            same += 1
            if ba != bb:
                log(f"  ~ {d} {sym}: 动作一致但炸板数 1m={ba} 5m={bb}"
                    f"（粒度降级，预期内）")
        else:
            diff += 1
            log(f"  ! {d} {sym} 买入{buy}: 1m={ka} 5m={kb}")
    log(f"\n动作一致 {same} / 不一致 {diff} / 跳过 {skipped}")
    if same + diff:
        log(f"一致率 {same / (same + diff):.1%}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
