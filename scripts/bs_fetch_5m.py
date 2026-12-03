"""用 baostock 拉取涨停股 5 分钟线（2020 起），供状态机回测使用。

为什么需要这份数据
------------------
TSP 本地的 ``kline_minute`` 只有 13 天全市场覆盖（2026-11-16..12-02），
状态机（10:00 判定 + 炸板宽限）因此只能验 11 个交易日。baostock 的 5 分钟
线自 2020 年起可得、48 bar/日、含 10:00 bar、``adjustflag='3'`` 不复权
（可直接与 ``limit_px`` 比较），可把样本扩到 1600+ 个交易日。

粒度降级（须在报告中披露）
--------------------------
5 分钟粒度下 ``GRACE_MIN=10`` 只剩 2 个采样点，``break_min`` 精度 ±5 分钟，
炸板宽限的判定精度低于 1 分钟线。文档 G1c 允许 5 分钟但要求披露误差。

单次请求上限
------------
baostock 单次返回 24000 行封顶（超过则 ``err=10001001`` 且数据被截断），
48 bar/日 → 每块最多 500 个交易日。这里按 400 交易日分块留余量。

用法
----
    python -I -X utf8 scripts/bs_fetch_5m.py --stats   # 只看计划
    python -I -X utf8 scripts/bs_fetch_5m.py           # 按默认口径抓

默认口径（2026-12 定）：**近一年**所有涨停股从 T 到 T+N 的 5 分钟线，
``--start 2025-12-03 --hold 12``，约 159,368 个 (股票,交易日) 对、
765 万行、9,241 个请求、≈ 7.6 小时。相比 2020 起全量（40.5M 行 / 38 小时）
是 5 倍缩减，且覆盖「T+1 买、T+2 卖」与「T+10 长持」两条路径的全部样本。

**耗时由返回行数决定，不由请求数决定**（实测约 3.4ms/行）。因此 `--hold`
与 `--start` 是唯一的两个减量手段。进度以 parquet 实际日期为准（不再相信
进度文件），先小窗口抓、以后 `--hold` 调大补抓即可，不会重抓已有日期。

服务端限频
----------
并发或过快会返回 ``err=10001011「黑名单用户」``，整个账号被临时拉黑且
``login`` 一起失败（实测踩过，需等人工解封）。故请求串行 + ``THROTTLE``
间隔，命中即长退避。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from limitup import data_loader as dl  # noqa: E402
from limitup import labels as lb  # noqa: E402

OUT_DIR = r"D:\TSP\data_bs\minute5"
LOG = r"D:\TSP\打板\logs\bs_fetch.log"
PROGRESS = os.path.join(OUT_DIR, "_progress.json")

MAX_DAYS_PER_CHUNK = 400      # 24000 行 / 48 bar ≈ 500 日，留余量
# 成本模型实测值：约 0.5 秒/请求 + 3 ms/行。按此模型遍历 hold × gap，
# HOLD=1 时 gap=3~5 最快（约 19.3 小时）；gap=10 反而 20.7h（多拉 48% 无用行），
# gap=20 更慢（25.5h）。故取下限附近的 3。
MERGE_GAP = 3
FIELDS = "date,time,open,high,low,close,volume,amount"
HOLD_WINDOW = 12             # 封板日之后还要抓的交易日数（用户口径 T..T+12）


def log(msg: str) -> None:
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# 服务端限频：并发或过快会返回 err=10001011「黑名单用户」，整个账号被临时
# 拉黑且 login 一起失败（实测踩过）。因此串行请求并留间隔；被拉黑后长退避。
THROTTLE = 0.3                # 每个请求后的固定间隔（秒）
BAN_WAIT = 1800               # 命中黑名单后的退避（秒）
BAN_RETRY = 6                 # 最多退避重试次数


def bs_code(symbol: str) -> str | None:
    """TSP ``600000.SH`` → baostock ``sh.600000``；北交所无 5 分钟线，跳过。"""
    code, _, mkt = symbol.partition(".")
    if mkt == "SH":
        return f"sh.{code}"
    if mkt == "SZ":
        return f"sz.{code}"
    return None


def plan_ranges(sealed_dates: list, cal: list[str], idx: dict,
                hold: int = HOLD_WINDOW,
                skip_days: set[str] | None = None) -> list[tuple[str, str]]:
    """把「封板日 + 其后 ``hold`` 个交易日」合并成连续区间，再按行数上限切块。

    ``cal`` 必须是 ``YYYY-MM-DD`` 字符串——baostock 不接受 ``date`` 对象，
    传进去只会得到「日期格式不正确」且 ``query`` 返回 None。

    ``skip_days`` 是已抓到的日期：从计划里剔掉后重新合并。这样 ``--hold``
    调大补抓时只请求缺的那部分，不重抓已有行。
    """
    days: set[int] = set()
    for d in sealed_dates:
        i = idx.get(d)
        if i is None:
            continue
        days.update(range(i, min(i + hold + 1, len(cal))))
    if skip_days:
        days = {i for i in days if cal[i] not in skip_days}

    if not days:
        return []
    arr = sorted(days)
    runs: list[list[int]] = [[arr[0]]]
    for a, b in zip(arr, arr[1:]):
        if b - a > MERGE_GAP:
            runs.append([b])
        else:
            runs[-1].append(b)

    out = []
    for run in runs:
        lo, hi = run[0], run[-1]
        while hi - lo + 1 > MAX_DAYS_PER_CHUNK:
            out.append((cal[lo], cal[lo + MAX_DAYS_PER_CHUNK - 1]))
            lo += MAX_DAYS_PER_CHUNK
        out.append((cal[lo], cal[hi]))
    return out


BANNED = "10001011"           # 服务端拉黑错误码


def fetch(bs, code: str, start: str, end: str) -> pl.DataFrame | None:
    """抓一段区间。命中黑名单时抛 ``RuntimeError("BANNED")`` 交由主循环退避。"""
    rs = bs.query_history_k_data_plus(
        code, FIELDS, start_date=start, end_date=end,
        frequency="5", adjustflag="3")
    time.sleep(THROTTLE)
    if rs is None:
        log(f"  ! {code} {start}..{end} 返回 None（日期或参数被拒绝）")
        return None
    if rs.error_code == BANNED:
        raise RuntimeError("BANNED")
    if rs.error_code != "0":
        log(f"  ! {code} {start}..{end} err={rs.error_code} {rs.error_msg}")
        return None
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        return None
    df = pl.DataFrame(rows, schema=FIELDS.split(","), orient="row")
    df = df.with_columns([
        pl.col("date").str.to_date(),
        pl.col("time").str.slice(8, 4).alias("hm"),
    ] + [pl.col(c).cast(pl.Float64)
         for c in ("open", "high", "low", "close", "volume", "amount")])
    return df.with_columns(pl.lit(code).alias("bs_code"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只抓前 N 只（试点）")
    ap.add_argument("--stats", action="store_true", help="只打印计划，不抓取")
    ap.add_argument("--start", default="2025-12-03")
    ap.add_argument("--hold", type=int, default=HOLD_WINDOW,
                    help="封板日之后还要的交易日数（默认 10，对齐 MAX_HOLD）")
    a = ap.parse_args()

    daily = lb.add_forward_fields(dl.load_daily(None))
    daily = daily.filter(pl.col("date") >= pl.lit(a.start).str.to_date())
    pool = daily.filter(pl.col("is_sealed"))
    # baostock 只接受 YYYY-MM-DD 字符串，calendar 与 idx 一律用字符串
    cal = sorted(d.isoformat() for d in daily["date"].unique().to_list())
    idx = {c: i for i, c in enumerate(cal)}

    sealed: dict[str, list] = {}
    for sym, d in zip(pool["symbol"].to_list(), pool["date"].to_list()):
        sealed.setdefault(sym, []).append(d.isoformat())
    # 取封板次数最多的股票优先（样本贡献大），稳定排序便于复现
    syms = sorted(sealed, key=lambda s: (-len(sealed[s]), s))
    if a.limit:
        syms = syms[: a.limit]

    os.makedirs(OUT_DIR, exist_ok=True)
    # 已抓日期以 parquet 实际内容为准（进度文件只作日志）。
    # 早先版本进度写的是 {sym: 段数}，用它会误判为"已抓完"或整只重抓。
    done: dict[str, set[str]] = {}
    for sym in syms:
        p = os.path.join(OUT_DIR, f"{sym.replace('.', '_')}.parquet")
        if os.path.exists(p):
            ds = pl.read_parquet(p, columns=["date"])["date"].unique()
            done[sym] = {d.isoformat() for d in ds.to_list()}

    total_req = 0
    plan: dict[str, list] = {}
    for sym in syms:
        r = plan_ranges(sealed[sym], cal, idx, a.hold, done.get(sym))
        if r:
            plan[sym] = r
            total_req += len(r)

    est_rows = 0
    for sym, ranges in plan.items():
        for s, e in ranges:
            est_rows += (idx[e] - idx[s] + 1) * 48
    est_h = (total_req * 0.5 + est_rows * 0.003) / 3600
    log(f"股票 {len(plan)}（跳过 {len(syms) - len(plan)} 只无缺口），"
        f"请求 {total_req}，hold={a.hold}，gap={MERGE_GAP}，"
        f"待抓约 {est_rows / 1e6:.1f}M 行，按实测成本估 ≈ {est_h:.1f} 小时")
    if a.stats:
        for sym in list(plan)[:5]:
            log(f"  {sym}: {len(plan[sym])} 段，首段 {plan[sym][0]}")
        return

    import baostock as bs

    def login() -> None:
        lg = bs.login()
        if lg.error_code != "0":
            log(f"login 失败 err={lg.error_code} {lg.error_msg}")
            if lg.error_code == BANNED:
                raise RuntimeError("BANNED")
            raise SystemExit(1)

    login()
    t0 = time.time()
    n_done = 0
    bans = 0
    for n, (sym, ranges) in enumerate(plan.items(), 1):
        code = bs_code(sym)
        if code is None:
            continue
        parts = []
        got: set[str] = set()
        for start, end in ranges:
            try:
                df = fetch(bs, code, start, end)
            except RuntimeError:
                bans += 1
                if bans > BAN_RETRY:
                    log(f"连续命中黑名单 {bans} 次，停止。已完成 {n_done} 只，"
                        f"断点记录在 {PROGRESS}")
                    bs.logout()
                    return
                log(f"!! 命中黑名单，退避 {BAN_WAIT // 60} 分钟后重试"
                    f"（第 {bans}/{BAN_RETRY} 次）")
                bs.logout()
                time.sleep(BAN_WAIT)
                login()
                continue
            if df is None:
                continue
            parts.append(df)
            got.update(d.isoformat() for d in df["date"].to_list())
        if not parts:
            continue
        new = pl.concat(parts).unique(subset=["date", "time"], keep="first")
        new = new.sort(["date", "time"]).with_columns(pl.lit(sym).alias("symbol"))
        path = os.path.join(OUT_DIR, f"{sym.replace('.', '_')}.parquet")
        if os.path.exists(path):
            # 增量合并：已有文件可能是更小 hold 抓的，不能覆盖
            old = pl.read_parquet(path)
            new = pl.concat([old, new]).unique(
                subset=["date", "time"], keep="first").sort(["date", "time"])
        new.write_parquet(path)
        done[sym] = done.get(sym, set()) | got
        json.dump({k: sorted(v) for k, v in done.items() if v},
                  open(PROGRESS, "w", encoding="utf-8"))
        n_done += 1
        el = time.time() - t0
        eta = el / n_done * (len(plan) - n_done) / 60
        log(f"[{n}/{len(plan)}] {sym} 新增 {sum(p.height for p in parts)} 行，"
            f"累计 {new.height} 行，累计 {el / 60:.1f} 分，预计剩余 {eta:.0f} 分")
    bs.logout()
    log("DONE")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
