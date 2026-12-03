# -*- coding: utf-8 -*-
"""L0 数据层：不复权日线 + 复权因子 + 分钟线（R-34 必需）。

数据源（AGENTS.md §2）：TSP 本地数据目录 ``D:/TSP/data``，原始数据只读。

关键口径（§4.1 R-45 双价并存）
--------------------------------
``kline_daily_enriched`` 里 ``open/high/low/close`` 是**前复权**价，
``raw_close/raw_high/raw_low`` 是**不复权**价；两者的比值

    f = close / raw_close

就是当日的复权折算系数（已验证：``high / f == raw_high``，误差 5.7e-14）。
由此可反推不复权开盘价 ``raw_open = open / f``。

于是：
  * 判定类（涨停价、封板、gap、P10）→ 一律用不复权价；
  * 收益类 → ``ret = sell_raw*f_sell / (buy_raw*f_buy) - 1``，
    等价于后复权算式 ``sell_px*adj_sell / (buy_px*adj_buy) - 1``，
    跨除权日不会产生假亏损（P-20）。

分钟线 ``kline_minute`` 的价格是**不复权**（已核对 ``minute.open == raw_open``），
因此状态机可直接与不复权 ``limit_px`` 比较。
"""
from __future__ import annotations

import datetime as dt
import glob
import os
from functools import lru_cache

import polars as pl

from . import config as C

_DAILY = f"{C.DATA}/kline_daily_enriched"
_MINUTE = f"{C.DATA}/kline_minute"
_INST = f"{C.DATA}/instruments/instruments.parquet"
_ADJ = f"{C.DATA}/adj_factor/all.parquet"
_GN = f"{C.DATA}/ext_data/ext_gn_ths/part.parquet"
_HY = f"{C.DATA}/ext_data/ext_hy_ths/part.parquet"


# ------------------------------------------------------------------ 日历
@lru_cache(maxsize=1)
def trading_days() -> tuple[str, ...]:
    """日线目录给出交易日历（升序）。"""
    ds = sorted(x.split("=", 1)[1] for x in os.listdir(_DAILY) if x.startswith("date="))
    return tuple(ds)


@lru_cache(maxsize=1)
def minute_days() -> tuple[str, ...]:
    ds = sorted(x.split("=", 1)[1] for x in os.listdir(_MINUTE) if x.startswith("date="))
    return tuple(ds)


def prev_day(d: str, n: int = 1) -> str | None:
    days = trading_days()
    try:
        i = days.index(d)
    except ValueError:
        return None
    return days[i - n] if i - n >= 0 else None


def next_day(d: str, n: int = 1) -> str | None:
    days = trading_days()
    i = days.index(d)
    return days[i + n] if i + n < len(days) else None


# ------------------------------------------------------------------ 标的表
@lru_cache(maxsize=1)
def instruments() -> pl.DataFrame:
    """``symbol / name / listing_date``。

    ``instruments.parquet`` 只覆盖 2469 只（活跃股），名称因此优先取
    同花顺概念表的 ``股票简称``（覆盖 5574 只）。``listing_date`` 只在
    instruments 里，缺失标的的次新剔除无法判定，标记为空。
    """
    inst = pl.read_parquet(_INST).select(["symbol", "listing_date", "float_shares"])
    inst = inst.with_columns(pl.col("listing_date").str.to_date("%Y-%m-%d", strict=False))
    names = pl.read_parquet(_GN).select(
        [pl.col("symbol"), pl.col("股票简称").alias("name")]).unique()
    return names.join(inst, on="symbol", how="full", coalesce=True)


def _float_shares_expr() -> pl.Expr:
    """流通股本 = ``volume(手) × 100 / (turnover_rate% / 100)``。

    实测与 instruments 表逐只一致（误差 0），因此全样本可用。
    volume 单位是手（100 股）。
    """
    return (pl.col("volume") * 10000 / pl.col("turnover_rate")).alias("float_shares")


def is_bj(symbol_col: str = "symbol") -> pl.Expr:
    return pl.col(symbol_col).str.ends_with(".BJ")


# ------------------------------------------------------------------ 涨跌幅限幅
def limit_pct_expr() -> pl.Expr:
    """限幅规则（§4.4 + R-54 制度断点）。

    * 科创板/科创板 CDR（688/689）：2019-07-22 起 20%
    * 创业板（300/301）：**2020-08-24 起** 20%，之前 10%（这是 R-54 的主断点）
    * 主板 ST：5%
    * 其余主板：10%

    注意：双创的 ST 票限幅仍是 20%，所以板块前缀优先于 ST 判断。
    """
    sym3 = pl.col("symbol").str.slice(0, 3)
    is_star = sym3.is_in(["688", "689"])
    is_gem = sym3.is_in(["300", "301"])
    gem20 = (pl.col("date") >= pl.lit(dt.date(2020, 8, 24), dtype=pl.Date))
    return (
        pl.when(is_star).then(C.PCT_GEM)
        .when(is_gem & gem20).then(C.PCT_GEM)
        .when(is_gem).then(C.PCT_MAIN)
        .when(pl.col("name").str.contains("ST")).then(C.PCT_ST)
        .otherwise(C.PCT_MAIN)
        .alias("limit_pct")
    )


def _derive(df: pl.DataFrame) -> pl.DataFrame:
    """在日线面板上派生涨停价、封板标记、复权系数等（§4.4）。"""
    df = df.with_columns([
        (pl.col("close") / pl.col("raw_close")).alias("f"),
        (pl.col("open") / (pl.col("close") / pl.col("raw_close"))).alias("raw_open"),
    ]).sort(["symbol", "date"])
    df = df.with_columns(
        pl.col("raw_close").shift(1).over("symbol").alias("pre_raw_close"))
    df = df.with_columns(limit_pct_expr())
    df = df.with_columns([
        (pl.col("pre_raw_close") * (1 + pl.col("limit_pct"))).round(2).alias("limit_px"),
        (pl.col("pre_raw_close") * (1 - pl.col("limit_pct"))).round(2).alias("limit_down_px"),
    ])
    df = df.with_columns([
        (pl.col("raw_high") >= pl.col("limit_px") - C.PRICE_EPS).alias("is_touched"),
        (pl.col("raw_close") >= pl.col("limit_px") - C.PRICE_EPS).alias("is_sealed"),
        ((pl.col("raw_high") - pl.col("raw_low")) / pl.col("pre_raw_close")).alias("amplitude"),
    ])
    df = df.with_columns([
        (pl.col("amplitude") <= C.AMP_STRICT).alias("is_amp_strict"),
        (pl.col("raw_open") >= pl.col("limit_px") - C.PRICE_EPS).alias("is_open_at_limit"),
        pl.col("is_sealed").shift(1).over("symbol").alias("pre_sealed"),
    ])
    df = df.with_columns([
        (pl.col("is_amp_strict") & pl.col("is_sealed")).alias("strict_one_word"),
        (pl.col("is_open_at_limit") & (pl.col("amplitude") < C.AMP_NEAR)).alias("near_one_word"),
        (pl.col("is_sealed") | pl.col("is_touched")).alias("in_pool"),
    ])
    return df


def load_daily(dates: list[str] | None = None,
               symbols: list[str] | None = None,
               with_instruments: bool = True) -> pl.DataFrame:
    """读取日线面板（不复权 + 复权系数 + 涨停派生字段），已排除北交所。

    为了得到 ``pre_raw_close``，实际读取区间会向前多取一天。
    """
    if dates is None:
        files = [f"{_DAILY}/date={d}/part.parquet" for d in trading_days()]
    else:
        ds = [d for d in sorted(set(dates)) if d in trading_days()]
        back = prev_day(ds[0])
        files = [f"{_DAILY}/date={d}/part.parquet"
                 for d in ([back] if back else []) + ds]
    df = pl.read_parquet(files)
    df = df.filter(~is_bj())
    if symbols is not None:
        df = df.filter(pl.col("symbol").is_in(symbols))
    if with_instruments:
        ins = instruments().select(
            ["symbol", "name", "listing_date",
             pl.col("float_shares").alias("float_shares_inst")])
        df = df.join(ins, on="symbol", how="left")
    else:
        df = df.with_columns([
            pl.lit(None, dtype=pl.Utf8).alias("name"),
            pl.lit(None, dtype=pl.Date).alias("listing_date"),
            pl.lit(None, dtype=pl.Float64).alias("float_shares_inst"),
        ])
    # 流通股本优先由换手率反推（全样本、与 instruments 逐只一致），缺换手率时回退
    df = df.with_columns(_float_shares_expr())
    df = df.with_columns(
        pl.coalesce([pl.col("float_shares"), pl.col("float_shares_inst")])
        .alias("float_shares")).drop("float_shares_inst")
    df = _derive(df)
    if dates is not None:
        df = df.filter(pl.col("date").is_in([dt.date.fromisoformat(d) for d in sorted(set(dates))]))
    return df


def load_daily_one(d: str) -> pl.DataFrame:
    """单日 + 前一日（用于算 pre_close / limit_px）。"""
    return load_daily([d])


# ------------------------------------------------------------------ 分钟线
def minute_file(d: str) -> str:
    return f"{_MINUTE}/date={d}/part.parquet"


def load_minute(d: str, symbols: list[str] | None = None) -> pl.DataFrame:
    """分钟线（不复权），附加 ``mi`` = hour*60+minute。

    ``mi=571`` 是首根 bar：其 ``open`` 即 09:25 集合竞价成交价，
    ``volume`` 含集合竞价成交量（已用日线总量核对）。
    """
    p = minute_file(d)
    if not os.path.exists(p):
        return pl.DataFrame(schema={"symbol": pl.Utf8, "mi": pl.Int32,
                                    "open": pl.Float64, "high": pl.Float64,
                                    "low": pl.Float64, "close": pl.Float64,
                                    "volume": pl.Float64, "amount": pl.Float64})
    m = pl.read_parquet(p)
    if symbols is not None:
        m = m.filter(pl.col("symbol").is_in(symbols))
    m = m.with_columns(
        (pl.col("datetime").dt.hour().cast(pl.Int32) * 60
         + pl.col("datetime").dt.minute().cast(pl.Int32)).alias("mi")
    ).drop("datetime").sort(["symbol", "mi"])
    return m


def minute_available(d: str) -> bool:
    return os.path.exists(minute_file(d))


# ------------------------------------------------------------------ 5 分钟线（baostock）
MINUTE5 = r"D:\TSP\data_bs\minute5"


def load_minute5(d: str, symbols: list[str] | None = None) -> pl.DataFrame:
    """baostock 5 分钟线，映射成与 :func:`load_minute` 相同的列。

    ``mi`` 取 bar 的**结束时刻**（``hm`` = ``0935`` → 575、``1000`` → 600、
    ``1500`` → 900），因此 ``price_at(bars, MI_1000)`` 取到的是 09:56–10:00
    这根 bar 的收盘价，与 1 分钟线口径一致。

    粒度降级（必须在报告中披露）：
      * ``GRACE_MIN=10`` 在 5 分钟下只剩 2 个采样点，炸板时长的精度是 ±5 分钟；
      * 首根 bar 是 09:35（不是 09:31），``MI_OPEN`` 那根取不到，``f30`` 只能用
        09:35 bar 近似，比 1 分钟线更粗。
    """
    empty = pl.DataFrame(schema={"symbol": pl.Utf8, "mi": pl.Int32,
                                 "open": pl.Float64, "high": pl.Float64,
                                 "low": pl.Float64, "close": pl.Float64,
                                 "volume": pl.Float64, "amount": pl.Float64})
    d0 = pl.lit(d).str.to_date()
    # 优先读按日期分区（`scripts/bs_repartition.py` 产出）：一天一个文件，
    # 单次查询只读 1 个 parquet。按 symbol 存放的源目录需要遍历数千个文件，
    # 全量抓完后单日查询会慢到无法迭代，故分区存在时走快路径。
    part = os.path.join(MINUTE5_BY_DATE, f"{d}.parquet")
    if os.path.exists(part):
        try:
            m = pl.read_parquet(part)
        except Exception:
            m = None
        if m is not None and m.height:
            if symbols is not None:
                m = m.filter(pl.col("symbol").is_in(symbols))
            if not m.height:
                return empty
            m = m.with_columns(
                (pl.col("hm").str.slice(0, 2).cast(pl.Int32) * 60
                 + pl.col("hm").str.slice(2, 2).cast(pl.Int32)).alias("mi")
            ).drop(["date", "hm"]).sort(["symbol", "mi"])
            cols = ["symbol", "mi", "open", "high", "low", "close",
                    "volume", "amount"]
            return m.select([c for c in cols if c in m.columns])

    files = (sorted(glob.glob(os.path.join(MINUTE5, "*.parquet")))
             if os.path.isdir(MINUTE5) else [])
    if not files:
        return empty
    parts = []
    for p in files:
        # 按 symbol 分文件存放，先读 symbol 再决定是否解析，避免全量扫描
        try:
            t = pl.read_parquet(p, columns=["symbol", "date", "hm", "open",
                                            "high", "low", "close", "volume", "amount"])
        except Exception:
            continue
        t = t.filter(pl.col("date") == d0)
        if not t.height:
            continue
        if symbols is not None:
            t = t.filter(pl.col("symbol").is_in(symbols))
        if t.height:
            parts.append(t)
    if not parts:
        return empty
    m = pl.concat(parts, how="diagonal_relaxed")
    m = m.with_columns(
        (pl.col("hm").str.slice(0, 2).cast(pl.Int32) * 60
         + pl.col("hm").str.slice(2, 2).cast(pl.Int32)).alias("mi")
    ).drop(["date", "hm"]).sort(["symbol", "mi"])
    return m


def minute5_available(d: str) -> bool:
    """5 分钟源里是否有这一天（用于判断能否扩样）。"""
    if not os.path.isdir(MINUTE5):
        return False
    d0 = pl.lit(d).str.to_date()
    for p in sorted(glob.glob(os.path.join(MINUTE5, "*.parquet")))[:1]:
        t = pl.read_parquet(p, columns=["date"])
        if t.filter(pl.col("date") == d0).height:
            return True
    return False


def minute_coverage(d: str) -> int:
    """当日分钟线覆盖的标的数（用于识别"只有 2~5 只"的稀疏日）。"""
    p = minute_file(d)
    if not os.path.exists(p):
        return 0
    return pl.scan_parquet(p).select(pl.col("symbol").n_unique()).collect().item()


# ------------------------------------------------------------------ 复权因子
@lru_cache(maxsize=1)
def adj_events() -> pl.DataFrame:
    """除权除息事件表（R-45 校验用）。"""
    a = pl.read_parquet(_ADJ)
    return a.with_columns(pl.col("trade_date").cast(pl.Date))


def adj_ratio(symbol: str, d: str) -> float:
    """由事件表还原 ``f = close/raw_close``（前复权折算系数）。

    ``ex_factor`` 是"除权前一日收盘 / 除权日理论开盘"的比例，
    因此 ``close = raw_close / Π(ex_factor | trade_date > d)``，
    即 ``f = 1 / Π``。已用 000001.SZ 全历史逐日核对。
    """
    a = adj_events().filter(pl.col("symbol") == symbol).sort("trade_date")
    if not a.height:
        return 1.0
    cutoff = dt.date.fromisoformat(d)
    prod = 1.0
    for r in a.filter(pl.col("trade_date") > cutoff).iter_rows(named=True):
        prod *= r["ex_factor"]
    return 1.0 / prod


# ------------------------------------------------------------------ 概念 / 行业
@lru_cache(maxsize=1)
def concept_map() -> pl.DataFrame:
    """``concept_long`` = 长表(symbol, concept)；``concept_count`` = 概念成分数。"""
    g = pl.read_parquet(_GN).select(
        [pl.col("symbol"), pl.col("所属概念").alias("concepts")])
    long = (g.with_columns(pl.col("concepts").str.split(";"))
             .explode("concepts")
             .rename({"concepts": "concept"})
             .filter(pl.col("concept").is_not_null() & (pl.col("concept") != "")))
    return long.unique()


@lru_cache(maxsize=1)
def industry_map() -> pl.DataFrame:
    h = pl.read_parquet(_HY).select(
        [pl.col("symbol"), pl.col("所属同花顺行业").alias("industry")])
    return h
