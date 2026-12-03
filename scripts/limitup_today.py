"""当日涨停池打分 + 次日可买池（T 日盘后用）。

用法：
    python -I -X utf8 scripts/limitup_today.py            # 取最新交易日
    python -I -X utf8 scripts/limitup_today.py 2026-12-02

口径
----
只用 T 日及以前的日线 + T 日分钟线，不涉及任何 T+1 数据，
所以只输出「名单 + 因子理由」，不输出收益/胜率类历史指标。
打分口径与 limitup/report.py 的 build_panel 完全一致
（因子 → 两级归一化 → 维度分 → 池内合成分），
区别只是这里只装 T 日一天需要的窗口，避免全量日线吃爆内存。
"""
from __future__ import annotations

import datetime as dt
import math
import os
import sys

import polars as pl

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

from csv_zh import write_csv_zh  # noqa: E402
from limitup import config as C  # noqa: E402
from limitup import data_loader as dl  # noqa: E402
from limitup import labels as lb  # noqa: E402
from limitup import normalize as nz  # noqa: E402
from limitup import scoring as sc  # noqa: E402
from limitup.factors import available_factors, build_all  # noqa: E402

LOOKBACK = 270


def score_one(d: str) -> tuple[pl.DataFrame, pl.DataFrame, bool]:
    """只装 T 日打分所需窗口，返回 (T 日全市场面板, T 日涨停池, D1 是否完整)。

    ``d1_ok=False`` 表示 D1 封板维度（30% 权重）缺失，分数只能当相对排序用，
    不能用于打板判定——调用方必须把这一点打给用户看，不能静默降级。
    """
    all_days = dl.trading_days()
    end = all_days.index(d)
    win = list(all_days[max(end - LOOKBACK, 0): end + 1])
    daily = lb.add_forward_fields(dl.load_daily(win))
    daily = daily.filter(
        pl.col("date").is_in([dt.date.fromisoformat(x) for x in win]))

    day_mask = pl.col("date") == dt.date.fromisoformat(d)
    pool_syms = sorted(
        daily.filter(day_mask & (pl.col("is_sealed") | pl.col("is_touched")))
        ["symbol"].to_list())
    minutes = {}
    d1_ok = False
    if pool_syms and dl.minute_available(d):
        try:
            m = dl.load_minute(d, pool_syms)
        except Exception as exc:  # 分钟线读失败仍出名单，但必须显式标注
            print(f"[警告] {d} 分钟线读取失败，D1 封板维度缺失：{exc}")
            m = None
        if m is not None and m.height:
            minutes[d] = m
            d1_ok = True
    elif pool_syms:
        print(f"[警告] {d} 无分钟线数据，D1 封板维度缺失")

    f = build_all(daily, minutes)
    factors = available_factors(f)
    z = nz.dimension_scores(nz.zscore_frame(f, factors))
    scored = sc.score_within_pool(z)
    panel = scored.filter(day_mask)
    return panel, panel.filter(pl.col("is_sealed")), d1_ok


def _hm(minute: float | None) -> str | None:
    """分钟序号 → HH:MM（571 = 09:31，首根 bar）。"""
    if minute is None or math.isnan(minute):
        return None
    m = int(round(minute))
    return f"{m // 60:02d}:{m % 60:02d}"


def build_view(pool: pl.DataFrame) -> pl.DataFrame:
    """池内展示视图：原始列 → 可读列，并附可买性标注。

    可买性是**独立于 score 的展示层判断**（与 v5 的 tradable 口径一致），
    不改动 v6.6 的分数：一字板今天买不到，但强度仍然可以很高。
    """
    v = pool.with_columns([
        (pl.col("float_shares") * pl.col("close") / 1e8).alias("float_cap_yi"),
        (-pl.col("F01")).alias("first_seal_min") if "F01" in pool.columns
        else pl.lit(None, dtype=pl.Float64).alias("first_seal_min"),
        (pl.col("amount") / 1e8).alias("amount_yi"),
    ])
    v = v.with_columns(
        pl.col("first_seal_min").map_elements(_hm, return_dtype=pl.Utf8)
        .alias("first_seal"),
        pl.col("name").fill_null("").str.contains("ST").alias("is_st"),
        (pl.col("amount") < 1e8).alias("thin_amt"),
    )
    v = v.with_columns(
        # 买不进只看「开盘价就在涨停价」（is_open_at_limit）：首封时刻早
        # 不代表开盘封板，城地香江 open 9.30 → 涨停 9.81 是 09:31 内拉板，
        # 竞价挂单仍可能成交。真一字（strict/near）都是它的子集。
        pl.when(pl.col("is_st")).then(pl.lit("ST剔除"))
        .when(pl.col("is_open_at_limit")).then(pl.lit("买不进-一字"))
        .when(pl.col("thin_amt")).then(pl.lit("偏难-成交额<1亿"))
        .when(pl.col("turnover_rate") > 30).then(pl.lit("偏难-换手>30%"))
        .otherwise(pl.lit("可")).alias("tradable"),
    )
    cols = ["symbol", "name", "consecutive_limit_ups", "first_seal", "close",
            "turnover_rate", "float_cap_yi", "amount_yi", "tradable"]
    dims = ["D1_seal", "D2_turn", "D3_sector", "D4_position", "D5_character"]
    cols += [c for c in dims if c in v.columns]
    cols += ["score"]
    out = v.select([c for c in cols if c in v.columns])
    return out.sort("score", descending=True, nulls_last=True)


ZH = {
    "symbol": "代码", "name": "名称", "consecutive_limit_ups": "连板数",
    "first_seal": "首封", "close": "收盘价", "turnover_rate": "换手率%",
    "float_cap_yi": "流通市值亿", "amount_yi": "成交额亿",
    "tradable": "可买性",
    "D1_seal": "D1封板", "D2_turn": "D2换手", "D3_sector": "D3板块",
    "D4_position": "D4位置", "D5_character": "D5股性",
    "score": "强度评分",
}


def main(dates: list[str]) -> None:
    for d in dates:
        if d not in dl.trading_days():
            print(f"{d} 不是交易日或日线未落库，跳过")
            continue
        panel, pool, d1_ok = score_one(d)
        touched = panel.filter(pl.col("is_touched") & ~pl.col("is_sealed"))
        print(f"\n===== {d}：涨停池 {pool.height} 只 / 触板未封 {touched.height} 只 =====")
        if not d1_ok:
            print("[警告] D1 封板维度缺失（30% 权重），分数仅可作相对排序，"
                  "不构成打板判定依据")
        if not pool.height:
            continue

        ladder = (pool.group_by("consecutive_limit_ups").agg(
            pl.len().alias("家数"), pl.col("score").max().alias("最高分"))
            .sort("consecutive_limit_ups", descending=True))
        print("\n[连板梯队]")
        print(ladder)

        out = build_view(pool)
        pl.Config.set_tbl_rows(120)
        pl.Config.set_tbl_cols(30)
        pl.Config.set_tbl_width_chars(200)
        print("\n[涨停池（按强度排序）]")
        print(out)

        try:
            os.makedirs(C.REPORTS, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(f"创建输出目录 {C.REPORTS} 失败：{exc}") from exc
        p = os.path.join(C.REPORTS, f"{d.replace('-', '')}_打分池.csv")
        write_csv_zh(out.rename(ZH), p)
        print(f"落盘 {p}")


if __name__ == "__main__":
    main(sys.argv[1:] or [dl.trading_days()[-1]])
