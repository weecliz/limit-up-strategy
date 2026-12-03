# -*- coding: utf-8 -*-
"""因子层（§5.1 因子总表）。

维度划分（§6.3）
----------------
D1 封板质量  F01 封板时间 F02 炸板次数 F06 板上成交占比 F07a 尾盘开板
D2 换手结构  F09 换手相对化 F10 流通市值 F11 股价
D3 板块题材  F13 板块涨停家数 F14 板块卡位 F15 板块连板高度 F16 题材新颖度
D4 位置形态  F17 20日偏离 F18a 创250日新高 F18b 套牢盘距离 F19 反包 F20 近5日炸板
D5 股性历史  F21 历史涨停次数 F22 个体打板收益 F23 历史最大连板

**数据可得性约束**（M0 结论，见 ``NOT_IMPLEMENTED``）：
  * F03/F04 依赖问财封单 ``seal_amt/seal_vol``，不可得 → 不实施；
  * F24–F27 依赖同花顺资金指标，本地无落库 → 不实施；
  * F13/F14/F16 的概念成分只有**当前快照**（无生效日），历史日期使用属
    轻微前视，报告中按"静态快照口径"披露。
"""
from __future__ import annotations

import datetime as dt

import polars as pl

from .. import config as C
from .. import data_loader as dl

# 泛概念剔除（与 v5 scripts/limitup_strength.py 一致）
GENERIC = {
    "融资融券", "转融通", "沪股通", "深股通", "富时罗素概念", "MSCI概念", "标普道琼斯A股",
    "证金持股", "汇金持股", "社保重仓", "QFII重仓", "基金重仓", "预盈预增", "业绩预增",
    "高送转", "破净股", "参股新三板", "股权转让(并购重组)", "举牌", "央企国企改革",
    "地方国资改革", "央企改革", "国企改革", "创投", "新股与次新股", "次新股", "壳资源",
    "ST板块", "股权激励", "回购增持", "增持回购", "专精特新",
}

# 方向：+1 越大越好 / -1 越小越好 / 0 非单调（走 §6.2 通道）
FACTOR_DIR = {
    "F01": +1, "F02": +1, "F06": -1, "F07a": -1,
    "F09": 0, "F10": 0, "F11": 0,
    "F13": +1, "F14": +1, "F15": +1, "F16": +1,
    "F17": -1, "F18a": +1, "F18b": +1, "F19": +1, "F20": -1,
    "F21": +1, "F22": +1, "F23": +1,
}

FACTOR_DESC = {
    "F01": "封板时间（首封分钟越早越好）",
    "F02": "炸板次数（越少越好）",
    "F06": "板上成交占比（越低越好）",
    "F07a": "尾盘开板（14:30 后破板，越少越好）",
    "F09": "换手相对化（U 形）",
    "F10": "流通市值（U 形）",
    "F11": "股价（U 形）",
    "F13": "板块涨停家数",
    "F14": "板块卡位（板内首封）",
    "F15": "板块连板高度",
    "F16": "题材新颖度",
    "F17": "20日偏离（越低越好）",
    "F18a": "创250日新高",
    "F18b": "套牢盘距离",
    "F19": "是否反包",
    "F20": "近5日是否炸板",
    "F21": "历史涨停次数（近250日）",
    "F22": "个体打板收益（收缩）",
    "F23": "历史最大连板",
}

DIM_FACTORS = {
    "D1_seal": ["F01", "F02", "F06", "F07a"],
    "D2_turn": ["F09", "F10", "F11"],
    "D3_sector": ["F13", "F14", "F15", "F16"],
    "D4_position": ["F17", "F18a", "F18b", "F19", "F20"],
    "D5_character": ["F21", "F22", "F23"],
}

NOT_IMPLEMENTED = {
    "F03": "封单强度：seal_amt 不可得（问财封单未落库）",
    "F04": "封流比：seal_vol 不可得",
    "F05": "封单衰减：需 L2 盘口（P3 不实施）",
    "F07b": "尾盘封单变化：需 L2（P3 不实施）",
    "F08": "换手率原始值：降级，主用 F09（§5.2）",
    "F12": "次新标记：上市日仅覆盖 44%，无法全样本判定",
    "F24": "主力控盘 CYW：同花顺指标未落库",
    "F25": "主力进出 ZLJC：同花顺指标未落库",
    "F26": "有庄控盘 ZJTJ：同花顺指标未落库",
    "F27": "量比 SG_LB：同花顺指标未落库",
    "F28": "龙虎榜游资数：dragon_tiger 仅 3 天",
    "F29": "竞价涨幅 gap：属入场层（decision.py），不进 D1–D6",
    "F30": "竞价量能比：属入场层（decision.py）",
    "F31": "竞价量比：样本仅 13 天，暂不纳入",
}

_MINUTE_POOL = {"first_seal_min", "breaks", "F01", "F02", "F06", "F07a"}


def _day_key(d) -> str:
    """``partition_by(as_dict=True)`` 的键在 Polars >= 1.2x 是 **tuple**，
    更早版本是标量。统一压成 ``YYYY-MM-DD`` 字符串：否则 ``str(d)`` 会得到
    ``(datetime.date(2026, 12, 2),)`` 这种脏值，与 ``_ds`` 对不上，
    整列因子被静默置空（2026-12-02 实测 D3 板块维度全为 null）。
    """
    if isinstance(d, (tuple, list)):
        d = d[0] if d else None
    if d is None:
        return ""
    if isinstance(d, (dt.date, dt.datetime)):
        return d.isoformat()
    return str(d)


# ------------------------------------------------------------------ D1
def micro(daily: pl.DataFrame, minutes: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """F01/F02/F06/F07a（分钟线口径）。

    ``F01 = -first_seal_min``、``F02 = -breaks``（方向统一为"越大越好"）。
    炸板次数按"封住 → 破板"的状态转换计数（与 v5 口径一致）。
    """
    rows = []
    for d, bars in minutes.items():
        dd = _day_key(d)
        day = daily.filter(pl.col("date") == pl.lit(dd).str.to_date())
        if not day.height or bars is None or not bars.height:
            continue
        pool = day.filter(pl.col("is_touched")).select(
            ["symbol", "limit_px", "volume"])
        if not pool.height:
            continue
        b = (bars.join(pool.select(["symbol", "limit_px"]), on="symbol", how="inner")
             .sort(["symbol", "mi"]))
        if not b.height:
            continue
        b = b.with_columns((pl.col("close") >= pl.col("limit_px") - C.PRICE_EPS)
                           .alias("_seal"))

        first = (b.filter(pl.col("_seal")).group_by("symbol")
                 .agg(pl.col("mi").min().alias("first_seal_min")))
        # 首封前成交量（用于 F06 板上成交占比）
        pre = (b.join(first, on="symbol", how="left")
               .filter(pl.col("mi") < pl.col("first_seal_min"))
               .group_by("symbol").agg(pl.col("volume").sum().alias("_vpre")))

        brk, tail = [], []
        for g in b.partition_by("symbol", maintain_order=True):
            sym = g["symbol"][0]
            sealed = g["_seal"].to_list()
            cnt, was = 0, False
            for s in sealed:
                if was and not s:
                    cnt += 1
                was = s
            brk.append({"symbol": sym, "breaks": cnt})
            t = g.filter(pl.col("mi") >= C.MI_1430)
            tail.append({"symbol": sym,
                         "tail_open": bool((~t["_seal"]).any()) if t.height else False})
        out = (first.join(pre, on="symbol", how="left")
               .join(pl.DataFrame(brk), on="symbol", how="left")
               .join(pl.DataFrame(tail), on="symbol", how="left")
               .join(pool.select(["symbol", "volume"]), on="symbol", how="left"))
        out = out.with_columns([
            pl.lit(dd).alias("_ds"),
            (-pl.col("first_seal_min")).cast(pl.Float64).alias("F01"),
            (-pl.col("breaks")).cast(pl.Float64).alias("F02"),
            (1.0 - pl.col("_vpre") / pl.col("volume")).alias("F06"),
            pl.col("tail_open").cast(pl.Int8).alias("F07a"),
        ])
        rows.append(out.select(["symbol", "_ds", "F01", "F02", "F06", "F07a"]))
    if not rows:
        return pl.DataFrame(schema={"symbol": pl.Utf8, "_ds": pl.Utf8,
                                    "F01": pl.Float64, "F02": pl.Float64,
                                    "F06": pl.Float64, "F07a": pl.Int8})
    return pl.concat(rows)


# ------------------------------------------------------------------ D2
def structure(daily: pl.DataFrame) -> pl.DataFrame:
    """F09 换手相对化 / F10 流通市值（对数） / F11 股价。"""
    d = daily.sort(["symbol", "date"]).with_columns(
        pl.col("turnover_rate").rolling_mean(20).over("symbol").alias("_ma20_turn"))
    d = d.with_columns([
        (pl.col("turnover_rate") / pl.col("_ma20_turn")).alias("F09"),
        (pl.col("raw_close") * pl.col("float_shares") / 1e8).log().alias("F10"),
        pl.col("raw_close").alias("F11"),
    ])
    return d.drop("_ma20_turn")


# ------------------------------------------------------------------ D3
def _concept_lu_stats(daily: pl.DataFrame,
                      hot_min: int = 3) -> tuple[pl.DataFrame, pl.DataFrame]:
    """逐日逐概念的涨停家数，及"近30日成为热门概念的天数"。"""
    cmap = dl.concept_map().filter(~pl.col("concept").is_in(list(GENERIC)))
    members = cmap.group_by("concept").agg(pl.len().alias("members"))
    days = daily.partition_by("date", as_dict=True)
    recs = []
    for d, day in days.items():
        dd = _day_key(d)
        lu = day.filter(pl.col("is_sealed")).select(
            ["symbol", "consecutive_limit_ups",
             pl.col("is_touched").alias("_t")])
        if not lu.height:
            continue
        g = cmap.filter(pl.col("symbol").is_in(lu["symbol"].to_list()))
        if not g.height:
            continue
        g = g.join(lu.select(["symbol", "consecutive_limit_ups"]),
                   on="symbol", how="inner")
        stat = (g.group_by("concept").agg([
            pl.col("symbol").n_unique().alias("lu_n"),
            pl.col("consecutive_limit_ups").max().alias("hi"),
            pl.col("symbol").alias("_syms"),
        ]))
        stat = stat.with_columns(pl.lit(dd).alias("_ds"))
        recs.append(stat)
    if not recs:
        return (pl.DataFrame(schema={"concept": pl.Utf8, "_ds": pl.Utf8,
                                     "lu_n": pl.Int32, "hi": pl.Int32}),
                pl.DataFrame(schema={"concept": pl.Utf8, "_ds": pl.Utf8,
                                     "hot30": pl.Int32}))
    allstat = pl.concat(recs)
    # 近30个交易日该概念成为热门（lu_n>=hot_min）的天数
    order = {d: i for i, d in enumerate(sorted(allstat["_ds"].unique().to_list()))}
    allstat = allstat.with_columns(
        pl.col("_ds").replace_strict(order, return_dtype=pl.Int32).alias("_di"))
    hot = (allstat.filter(pl.col("lu_n") >= hot_min)
           .group_by("concept").agg(pl.col("_di").alias("_hot_days")))
    hot_rows = []
    for r in hot.iter_rows(named=True):
        for ds, di in order.items():
            n = sum(1 for x in r["_hot_days"] if 0 < di - x <= 30)
            hot_rows.append({"concept": r["concept"], "_ds": ds, "hot30": n})
    hot_df = pl.DataFrame(hot_rows, schema={"concept": pl.Utf8, "_ds": pl.Utf8,
                                            "hot30": pl.Int32})
    return allstat, hot_df


def sector(daily: pl.DataFrame, hot_min: int = 3) -> pl.DataFrame:
    """F13 板块涨停家数 / F14 板块卡位 / F15 板块连板高度 / F16 题材新颖度。

    ``F13`` 用概念涨停家数的**均值**（不是 max），避免"一只妖股拉高整板"。
    只统计涨停家数 >= ``hot_min`` 的概念，否则泛概念会把所有票拉平。
    """
    cmap = dl.concept_map().filter(~pl.col("concept").is_in(list(GENERIC)))
    stat, hot = _concept_lu_stats(daily, hot_min)
    if not stat.height:
        return pl.DataFrame(schema={"symbol": pl.Utf8, "_ds": pl.Utf8,
                                    "F13": pl.Float64, "F14": pl.Int8,
                                    "F15": pl.Float64, "F16": pl.Float64})
    fsm = None
    if "first_seal_min" in daily.columns:
        fsm = daily.select(["symbol", "date", "first_seal_min"])

    out = []
    for d, day in daily.partition_by("date", as_dict=True).items():
        dd = _day_key(d)
        s = stat.filter(pl.col("_ds") == dd).filter(pl.col("lu_n") >= hot_min)
        if not s.height:
            continue
        lu = day.filter(pl.col("is_sealed"))
        if not lu.height:
            continue
        g = cmap.filter(pl.col("symbol").is_in(lu["symbol"].to_list()))
        if not g.height:
            continue
        j = g.join(s.select(["concept", "lu_n", "hi"]), on="concept", how="inner")
        if not j.height:
            continue
        per = (j.group_by("symbol").agg([
            pl.col("lu_n").mean().alias("F13"),
            pl.col("hi").max().cast(pl.Float64).alias("F15"),
            pl.col("concept").alias("_concepts"),
        ]))
        # F16 题材新颖度：1/(1+近30日热门天数)，取该股最优（最新颖）概念
        h = hot.filter(pl.col("_ds") == dd).select(["concept", "hot30"])
        jj = j.join(h, on="concept", how="left").with_columns(
            (1.0 / (1.0 + pl.col("hot30").fill_null(0))).alias("_nov"))
        nov = jj.group_by("symbol").agg(pl.col("_nov").max().alias("F16"))
        per = per.join(nov, on="symbol", how="left").drop("_concepts")
        # F14 板块卡位：所属热门概念内首封时间最早
        if fsm is not None:
            f = (fsm.filter(pl.col("date") == pl.lit(dd).str.to_date())
                 .select(["symbol", "first_seal_min"]))
            jj2 = j.join(f, on="symbol", how="left")
            f14 = (jj2.filter(pl.col("first_seal_min").is_not_null())
                   .with_columns(pl.col("first_seal_min").min().over("concept")
                                 .alias("_min_fsm"))
                   .with_columns((pl.col("first_seal_min") <= pl.col("_min_fsm") + 1)
                                 .cast(pl.Int8).alias("_is_first"))
                   .group_by("symbol").agg(pl.col("_is_first").max().alias("F14")))
            per = per.join(f14, on="symbol", how="left")
        per = per.with_columns(pl.lit(dd).alias("_ds"))
        out.append(per)
    if not out:
        return pl.DataFrame(schema={"symbol": pl.Utf8, "_ds": pl.Utf8,
                                    "F13": pl.Float64, "F14": pl.Int8,
                                    "F15": pl.Float64, "F16": pl.Float64})
    return pl.concat(out, how="diagonal_relaxed")


# ------------------------------------------------------------------ D4
def position(daily: pl.DataFrame) -> pl.DataFrame:
    """F17 20日偏离 / F18a 创新高 / F18b 套牢盘距离 / F19 反包 / F20 近5日炸板。"""
    d = daily.sort(["symbol", "date"]).with_columns([
        pl.col("raw_close").rolling_mean(20).over("symbol").alias("_ma20"),
        pl.col("raw_high").rolling_max(250).over("symbol").alias("_hi250"),
        pl.col("raw_close").shift(1).over("symbol").alias("_pc1"),
        pl.col("raw_open").shift(1).over("symbol").alias("_po1"),
        pl.col("is_touched").cast(pl.Int8).rolling_sum(5).over("symbol")
        .alias("_touch5"),
        pl.col("is_sealed").shift(1).over("symbol").alias("_sealed1"),
    ])
    d = d.with_columns([
        (pl.col("raw_close") / pl.col("_ma20") - 1).alias("F17"),
        (pl.col("raw_close") >= pl.col("_hi250") - C.PRICE_EPS).cast(pl.Int8)
        .alias("F18a"),
    ])
    d = d.with_columns(
        ((pl.col("_hi250") - pl.col("raw_close")) / pl.col("raw_close")).alias("_gap_hi"))
    d = d.with_columns([
        pl.when(pl.col("F18a") == 1).then(0.0).otherwise(pl.col("_gap_hi"))
        .alias("F18b"),
        ((pl.col("_pc1") < pl.col("_po1")) & pl.col("is_sealed")).cast(pl.Int8)
        .alias("F19"),
        ((pl.col("_touch5") > 0) & (~pl.col("_sealed1").fill_null(False)))
        .cast(pl.Int8).alias("F20"),
    ])
    return d.drop(["_ma20", "_hi250", "_pc1", "_po1", "_touch5", "_sealed1",
                   "_gap_hi"])


# ------------------------------------------------------------------ D5
def character(daily: pl.DataFrame, n_win: int = 250,
              f22_win: int = 60) -> pl.DataFrame:
    """F21 近250日涨停次数 / F22 个体打板收益（收缩） / F23 历史最大连板。

    F22 用 ``L_fix`` 的近 60 日收缩均值（§5.3）：
    ``F22_i = (n_i*mu_i + k*mu_pool) / (n_i + k)``，``k=3``。
    全部 ``shift(1)``，只用 T 日及以前的信息。
    """
    keys = pl.col("symbol")
    d = daily.sort(["symbol", "date"]).with_columns([
        pl.col("is_sealed").cast(pl.Int8).rolling_sum(n_win).over(keys)
        .shift(1).over(keys).alias("F21"),
        pl.col("consecutive_limit_ups").rolling_max(n_win).over(keys)
        .shift(1).over(keys).alias("F23"),
        pl.col("L_fix").rolling_mean(f22_win).over(keys)
        .shift(1).over(keys).alias("_mu"),
        pl.col("L_fix").is_not_null().cast(pl.Int32).rolling_sum(f22_win)
        .over(keys).shift(1).over(keys).alias("_n"),
    ])
    pool_mu = pl.col("L_fix").median()
    return d.with_columns([
        pl.when(pl.col("_n").is_null() | (pl.col("_n") == 0))
        .then(pool_mu)
        .otherwise((pl.col("_n").cast(pl.Float64) * pl.col("_mu")
                    + C.F22_K * pool_mu) / (pl.col("_n").cast(pl.Float64) + C.F22_K))
        .alias("F22"),
    ]).drop(["_mu", "_n"])


# ------------------------------------------------------------------ 汇总
def build_all(daily: pl.DataFrame,
              minutes: dict[str, pl.DataFrame] | None = None) -> pl.DataFrame:
    """拼装全部可得因子。

    ``minutes`` 用 ``{date: bars}`` 传入；为空则 D1（F01/F02/F06/F07a）缺失。
    ``daily`` 必须已含 ``L_fix``（先跑 labels.add_forward_fields）。
    """
    d = structure(daily)
    d = position(d)
    d = character(d)
    d = d.with_columns(pl.col("date").cast(pl.Utf8).alias("_ds"))
    if minutes:
        mi = micro(d, minutes)
        if mi.height:
            d = d.join(mi, on=["symbol", "_ds"], how="left")
    sec = sector(d)
    if sec.height:
        d = d.join(sec, on=["symbol", "_ds"], how="left")
    return d


def available_factors(df: pl.DataFrame) -> list[str]:
    """面板里实际存在且非全空的因子。"""
    out = []
    for f in FACTOR_DESC:
        if f in df.columns and df[f].null_count() < df.height:
            out.append(f)
    return out
