# -*- coding: utf-8 -*-
"""标签体系（§9.1 R-47）与复权收益（§7.3.8 R-45）。

四层标签
--------
==================  ==================================  ==========
标签                定义                                可交易
==================  ==================================  ==========
``L_fix``           ``close_1 / open_1 - 1``            否（仅统计）
``L_fix2``          ``open_2 / open_1 - 1``             是
``L_tradable``      ``close_2 / open_1 - 1``            是（固定基准）
``L_real``          状态机卖出 ``sell/buy - 1``          是
==================  ==================================  ==========

**硬规则**（R-47）：因子检验只用 ``L_fix``；回测与业绩陈述只用
``L_real`` 与 ``L_tradable``。两者不得混用。

复权算式（R-45）：``ret = sell_raw*f_sell / (buy_raw*f_buy) - 1``。
``f = close / raw_close``（见 data_loader），等价于后复权口径。
"""
from __future__ import annotations

import polars as pl

from . import config as C


def calc_trade_return(buy_px: float, buy_f: float,
                      sell_px: float, sell_f: float) -> float:
    """R-45：``ret = sell_px*sell_adj/(buy_px*buy_adj) - 1``。

    严禁 ``sell_px/buy_px - 1``：跨除权日会产生 −1.5% ~ −50% 的假亏损（P-20）。
    """
    return sell_px * sell_f / (buy_px * buy_f) - 1.0


def calc_gap(open_1: float, pre_close: float) -> float:
    """竞价涨幅（不复权，实际成交价的涨幅）。"""
    return open_1 / pre_close - 1.0


def build_fix_labels(df: pl.DataFrame) -> pl.DataFrame:
    """输入需含 ``symbol,date,open,close,f,raw_open,pre_raw_close``
    以及下一/两日的 ``open_1/close_1/open_2/close_2`` 与对应 ``f``。

    返回附加 ``gap / L_fix / L_fix2 / L_tradable`` 的面板。
    """
    df = df.with_columns([
        (pl.col("open_1") / pl.col("pre_raw_close") - 1).alias("gap"),
        # 同一交易日内 f 相同，故 L_fix 与复权与否无关；仍显式写出以对齐口径
        (pl.col("close_1") * pl.col("f_1") / (pl.col("open_1") * pl.col("f_1")) - 1)
        .alias("L_fix"),
        (pl.col("open_2") * pl.col("f_2") / (pl.col("open_1") * pl.col("f_1")) - 1)
        .alias("L_fix2"),
        (pl.col("close_2") * pl.col("f_2") / (pl.col("open_1") * pl.col("f_1")) - 1)
        .alias("L_tradable"),
    ])
    return df


def add_forward_fields(daily: pl.DataFrame) -> pl.DataFrame:
    """在 T 日行上挂 T+1 / T+2 的竞价与收盘（用于标签与入场）。"""
    d = daily.sort(["symbol", "date"])
    keys = pl.col("symbol")
    out = d.with_columns([
        pl.col("raw_open").shift(-1).over(keys).alias("open_1"),
        pl.col("raw_close").shift(-1).over(keys).alias("close_1"),
        pl.col("raw_high").shift(-1).over(keys).alias("high_1"),
        pl.col("raw_low").shift(-1).over(keys).alias("low_1"),
        pl.col("f").shift(-1).over(keys).alias("f_1"),
        pl.col("limit_px").shift(-1).over(keys).alias("limit_px_1"),
        pl.col("limit_down_px").shift(-1).over(keys).alias("limit_down_px_1"),
        pl.col("is_sealed").shift(-1).over(keys).alias("sealed_1"),
        pl.col("amount").shift(-1).over(keys).alias("amount_1"),
        pl.col("volume").shift(-1).over(keys).alias("volume_1"),
        pl.col("raw_open").shift(-2).over(keys).alias("open_2"),
        pl.col("raw_close").shift(-2).over(keys).alias("close_2"),
        pl.col("f").shift(-2).over(keys).alias("f_2"),
        pl.col("date").shift(-1).over(keys).alias("date_1"),
        pl.col("date").shift(-2).over(keys).alias("date_2"),
    ])
    out = out.with_columns([
        (pl.col("open_1") / pl.col("raw_close") - 1).alias("gap"),
        (pl.col("close_1") / pl.col("open_1") - 1).alias("L_fix"),
        (pl.col("open_2") * pl.col("f_2") / (pl.col("open_1") * pl.col("f_1")) - 1)
        .alias("L_fix2"),
        (pl.col("close_2") * pl.col("f_2") / (pl.col("open_1") * pl.col("f_1")) - 1)
        .alias("L_tradable"),
    ])
    return out


def auction_vol_expr() -> pl.Expr:
    """R-57 的 ``auction_vol_1``：取 T+1 首根分钟 bar 的成交量。

    该 bar（mi=571）覆盖 09:25 集合竞价 + 09:30–09:31 连续竞价，
    因此**高估**竞价量（偏乐观方向）。当前数据源无 9:25 封单量
    （``auction_scan`` 表未落库），只能走 ``QUEUE_DISCOUNT`` 分支，
    此偏差在报告中披露（G22 待实盘抽样校准）。
    """
    return pl.col("vol_1").alias("auction_vol_1")


def label_coverage(df: pl.DataFrame) -> dict:
    """标签可算率（M1 交付物）。"""
    n = df.height
    if not n:
        return {}
    return {
        "样本数": n,
        "gap可得率": 1 - df["gap"].null_count() / n,
        "L_fix可得率": 1 - df["L_fix"].null_count() / n,
        "L_tradable可得率": 1 - df["L_tradable"].null_count() / n,
    }


def is_tradable_gap(gap: float | None) -> bool:
    """§7.2.3 第 3 条：gap > 7% 直接放弃。"""
    return gap is not None and gap <= C.GAP_CAP
