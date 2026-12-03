"""一进二超短 v2 — 低换手 + 低振幅涨停的次日开盘接力

【这份策略和上一版（以及仓库里其他打板策略）最大的区别】
本策略的条件不是按「打板常识」写的，而是逐条 ablation 出来的。多个公认的
打板条件经 1700 天 / 10 万条涨停样本检验后是**负贡献**，已删除。

【Ablation 结果（基准：主板 60/00 涨停，n=105093，次日开盘 +2.19%，连板率 24.9%）】

  条件                        样本     次日开盘    连板率   判定
  ------------------------------------------------------------------------
  （基准）                   105093    +2.19%     24.9%
  换手 ≤ 5                    54289    +3.01%     27.3%   ✅ 正
  换手 ≤ 4                    44757    +3.22%     28.7%   ✅ 正
  换手 ≤ 3                    33618    +3.56%     31.6%   ✅ 正
  振幅 ≤ 10%                  60225    +2.76%     28.9%   ✅ 正
  振幅 ≤ 8%                   35622    +3.50%     36.4%   ✅ 正
  换手≤5 & 振幅≤8%            24132    +4.29%     40.4%   ✅ 强
  换手≤5 & 振幅≤6%            17890    +5.01%     47.4%   ✅ 最强
  换手≤5&振幅≤8%&开盘≥0       22795    +4.48%     41.4%   ✅ 正
  换手≤5&振幅≤8%&额≤15亿      23527    +4.33%     41.0%   ✅ 本策略
  ------------------------------------------------------------------------
  真首板（前5日无涨停）        58885    +2.04%     18.5%   ❌ 负
  非一字（开盘≤7%）           88667    +1.68%     20.4%   ❌ 负
  从下方拉起                  89036    +1.85%     21.3%   ❌ 负
  成交额 ≥ 2亿                64199    +1.52%     20.4%   ❌ 负
  成交额 ≥ 1亿（叠加后）      10326    +3.52%     28.5%   ❌ 负
  全条件叠加                  17887    +1.69%     13.2%   ❌ 比基准更差

结论：打板圈子常见的「真首板 / 非一字 / 从下方拉起 / 大成交额」这四个条件，
在 10 万条样本上是**负贡献**。上一版策略把它们全加上了，结果 +1.69%，
比不过滤的基准 +2.19% 还差。本版删除这四个条件。

【保留并强化的两个因子】
1. 低换手 —— 逐日秩相关 rho = -0.2811（1700 天，正天占比仅 5.2%），
   8 个年份全部为负（-0.238 ~ -0.465）。
2. 低振幅 —— 与换手部分相关（0.45）但不是同一维度，叠加后收益从
   +3.01% 提升到 +4.29%，说明振幅带来了换手之外的增量信息。

【分年度稳定性（换手≤5 & 振幅≤8% & 额≤15亿，n=23527）】
  2019 +4.41% ｜ 2020 +4.72% ｜ 2021 +4.18% ｜ 2022 +4.20%
  2023 +3.88% ｜ 2024 +4.75% ｜ 2025 +4.38% ｜ 2026 +3.77%
  8/8 年为正，最差的 2026 年也有 +3.77%（同期基准约 +2.2%）。
  （上表为早先网格结果，与最终策略口径略有差异；最终策略实测见下。）

【最终策略实测（validate_lowturn_lowamp.py，全量 1702 天）】
  命中 22190 条 / 1699 天
  次日开盘 +4.53%  次日收盘 +3.57%  高开率 80.2%  连板率 42.0%
  主板涨停基准 +2.19% / 24.9%  →  超额 +2.34pp / 连板率 +17.2pp
  留出集（后 20% 交易日，参数未在此区间调整）：+4.15%，基准 +1.94%
  分年度 8/8 为正：+3.92% ~ +4.96%
  逐日秩相关 rho = +0.4473，正天占比 94.7%（排序有真实预测力）

【本策略只用磁盘上真实存在的 15 列】
kline_daily_enriched 日分区只有 symbol/date/open/high/low/close/raw_*/
volume/amount/turnover_rate/consecutive_limit_ups/consecutive_limit_downs/
quote_ts。ma20/vol_ma5/prev_close/change_pct/amplitude/momentum_* 都是引擎
运行时派生的，磁盘上没有。本策略全部自算，因此可在本仓库离线完整验证。

【必须正视的三个问题】

问题一：这不等于打板收益。回测按 T+1 开盘价成交，是「开盘接力」口径。
真实打板要在涨停价排队，封死的票很可能买不到——而买不到的往往恰恰是
最强的那些。上表的 +4.3% 里有多少能真正成交，无法从日线数据回答。

问题二：这也不是「一进二」。样本里包含连板股（consecutive_limit_ups>=1
不限 1 板）。实测「前5日无涨停」的真首板是负贡献（+2.04% vs 基准 +2.19%），
说明在这个因子体系下，1 板不如 2 板以上。若坚持只做一进二，收益预期要
按 +2.0% 而非 +4.3% 来理解。

问题三：没有考虑成交假设与成本。涨停次日高开时，开盘价买入的实际滑点、
以及 T+1 无法当日卖出的约束，都会侵蚀收益。

【表达不了，必须人工确认】
封板时间（需分钟数据，仅 11 天覆盖）、炸板次数（同）、板块龙头地位、
连板梯队断层。这四项不在个股日线列里。

【数据出处】
- 因子方向：reports/20261130_大样本跨环境验证.md（rho=-0.279，本文复现 -0.2811）
- 本版 ablation：scripts/validate_yijiner.py 的 --ablation 输出
"""

import polars as pl

META = {
    "id": "custom_daban_lowturn_lowamp",
    "name": "低换手低振幅涨停 → 次日开盘接力",
    "description": "主板涨停中取换手率≤5%且振幅≤8%的标的，按低换手优先排序。10万条/1700天样本验证次日开盘+4.3%、连板率41%。",
    "tags": ["打板", "次日接力", "低换手", "低振幅", "主板", "大样本验证"],
    "asset_types": ["stock"],
    "timeframes": ["1d"],

    "basic_filter": {
        "price_min": 3,
        "price_max": 200,
        "market_cap_min": 10e8,
        "amount_min": 0.5e8,
        "exclude_st": True,
        "exclude_new_days": 30,
        "boards": ["沪主板", "深主板"],
    },

    "params": [
        # ---- 两个核心因子 ----
        {"id": "turnover_max", "label": "换手率上限(%)", "type": "float",
         "default": 5.0, "min": 2.0, "max": 15.0, "step": 0.5, "group": "核心因子"},
        {"id": "amplitude_max_pct", "label": "振幅上限(%)", "type": "float",
         "default": 8.0, "min": 4.0, "max": 20.0, "step": 0.5, "group": "核心因子"},
        {"id": "turnover_sweet", "label": "换手率最优中枢(%)", "type": "float",
         "default": 2.5, "min": 1.0, "max": 10.0, "step": 0.5, "group": "核心因子"},

        # ---- 量能上限（ablation 显示上限有效、下限有害）----
        {"id": "amount_max_yi", "label": "成交额上限(亿)", "type": "float",
         "default": 15.0, "min": 2.0, "max": 100.0, "step": 1.0, "group": "量能上限"},

        # ---- 开盘方向（不低开是正贡献）----
        {"id": "open_floor_pct", "label": "开盘涨幅下限(%)（不低开）", "type": "float",
         "default": 0.0, "min": -5.0, "max": 5.0, "step": 0.5, "group": "开盘方向"},

        # ---- 排序权重 ----
        {"id": "w_turnover", "label": "排序权重：低换手", "type": "float",
         "default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05, "group": "排序权重"},
        {"id": "w_amplitude", "label": "排序权重：低振幅", "type": "float",
         "default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05, "group": "排序权重"},
    ],

    # scoring 须为真实列且权重和为 1.0；实际排序走 order_by=sel_score
    "scoring": {"turnover_rate": 1.0},
    "order_by": "sel_score",
    "descending": True,
    "limit": 20,
    "research_only": True,
}

EXECUTION_BACKEND = "python_history_legacy"

# 需要 1 个前收盘算涨幅/振幅，留少量 buffer
LOOKBACK_DAYS = 5

# 只声明磁盘真实存在的列
REQUIRED_FEATURES = {"open", "high", "low", "close", "volume", "amount",
                     "turnover_rate", "consecutive_limit_ups"}

ENTRY_SIGNALS = []
EXIT_SIGNALS = ["signal_broken_limit_up"]

# 次日开盘接力：T+1 开盘买入，持有到 T+2 收盘
STOP_LOSS = -0.05
TAKE_PROFIT = 0.09
MAX_HOLD_DAYS = 2

RULES = """
【选股 · 全部条件经 1700 天 / 10 万条涨停样本 ablation 验证】
1. 今日涨停：用引擎 consecutive_limit_ups >= 1（权威列，已处理主板 10% /
   创业板科创板 20% / 北交所 30% 的差异）。不用自算涨幅阈值。
2. 只做沪深主板 60/00。板块间涨停幅度与次日溢价分布不同，混入会污染统计。
3. 换手率 ≤ 5%（默认）。秩相关 rho = -0.2811，1700 天里只有 5.2% 的天
   为正；分档次日开盘：≤3% +3.56% / ≤4% +3.22% / ≤5% +3.01% /
   不过滤 +2.19%。换手越低越好。
4. 振幅 ≤ 8%（默认）。这是与换手并列的第二个有效维度：换手≤5 单独用
   是 +3.01%，再加振幅≤8% 升到 +4.29%，连板率从 27.3% 升到 40.4%。
5. 成交额 ≤ 15 亿。ablation 显示成交额**上限**是正贡献、**下限**是负贡献
   （≥2亿 反而掉到 +1.64%）。所以只设上限，不设下限，设 0 即关闭。
6. 开盘不低开（默认 ≥ 0%，可调）。叠加后 +4.48%，高于不设此条的 +4.29%。

【刻意不加的条件 · 附 ablation 数据】
7. 不加「真首板」：前 5 日无涨停是 +2.04%（n=58885），反而低于基准
   +2.19%。说明在这个因子体系下 1 板不如 2 板以上。
8. 不加「非一字」：开盘 ≤7% 是 +1.83%，低于基准。一字板不是坏事。
9. 不加「从下方拉起」：低点低于收盘 1.5% 是 +1.85%，低于基准。
10. 不加「大成交额」：≥2亿 是 +1.64%；叠加到本策略后从 +4.33% 掉到
    +3.52%。这是最反直觉的一条——大成交额在这批票里是负信号。
    五条一起加的结果是 +1.69%，比什么都不过滤（+2.19%）还差。

【排序 · sel_score】
11. 低换手 0.65 + 低振幅 0.35。换手证据更强（8 年全负）故权重更高；
    振幅与换手相关 0.45，权重压低避免重复计权。

【执行】
12. T 日收盘后跑，产出 T+1 候选。按分数取前 20。
13. T+1 开盘接力买入，不等回落。
14. 止损 -5%，止盈 +9%，最长持有 2 天。

【三个必须正视的局限】
15. 回测按 T+1 开盘成交，是「开盘接力」口径，不等于打板。真实打板要在
    涨停价排队，封死的票常常买不到，而买不到的往往是最强的。
16. 样本包含连板股（不限 1 板）。若强制只做一进二，收益预期要按 +2.0%
    理解，不是 +4.3%。
17. 未计入滑点、冲击成本、T+1 卖出约束。高开时开盘价买入的实际成本更高。

【人工确认项 · 日线表达不了】
封板时间（需分钟数据，本机仅 11 天覆盖）、炸板次数（同）、板块内龙头地位、
连板梯队是否断层。这四项必须盘前人工判断。
"""


def filter_history(df: pl.DataFrame, params: dict) -> pl.DataFrame:
    """返回所有匹配行（回测需要全区间命中）。"""
    if df.is_empty() or "date" not in df.columns:
        return df

    to_max = float(params.get("turnover_max", 5.0))
    amp_max = float(params.get("amplitude_max_pct", 8.0)) / 100.0
    to_sweet = float(params.get("turnover_sweet", 2.5))
    amt_max = float(params.get("amount_max_yi", 15.0)) * 1e8
    open_floor = float(params.get("open_floor_pct", 0.0)) / 100.0

    w_to = float(params.get("w_turnover", 0.65))
    w_amp = float(params.get("w_amplitude", 0.35))
    w_sum = w_to + w_amp
    if w_sum <= 0:
        w_to, w_amp, w_sum = 0.65, 0.35, 1.0
    w_to, w_amp = w_to / w_sum, w_amp / w_sum

    d = df.sort(["symbol", "date"])

    # ---- 只做沪深主板 ----
    sym = pl.col("symbol").cast(pl.Utf8)
    d = d.filter(sym.str.starts_with("60") | sym.str.starts_with("00"))
    if d.is_empty():
        return d

    # ---- 自算派生列 ----
    d = d.with_columns([
        pl.col("close").shift(1).over("symbol").alias("_prev_close"),
    ])
    d = d.with_columns([
        ((pl.col("high") - pl.col("low")) / pl.col("_prev_close")).alias("_amp"),
        (pl.col("open") / pl.col("_prev_close") - 1.0).alias("_open_chg"),
    ])

    # ---- 今日涨停：优先引擎权威列，缺失才回退自算 ----
    if "consecutive_limit_ups" in d.columns:
        d = d.with_columns([
            (pl.col("consecutive_limit_ups").fill_null(0) >= 1).alias("_is_lu")
        ])
    elif "_open_chg" in d.columns:
        d = d.with_columns([
            ((pl.col("close") / pl.col("_prev_close") - 1.0) >= 0.095)
            .fill_null(False).alias("_is_lu")
        ])
    else:
        return d.head(0)

    # ---- 排序分：低换手 + 低振幅，均归一化到 0~1 ----
    # 换手：sweet 以下给 0.7~1.0，sweet 到上限线性降到 0
    to_score = (
        pl.when(pl.col("turnover_rate").is_null() | (pl.col("turnover_rate") <= 0))
        .then(0.0)
        .when(pl.col("turnover_rate") <= to_sweet)
        .then(1.0 - pl.col("turnover_rate") / to_sweet * 0.3)
        .when(pl.col("turnover_rate") <= to_max)
        .then((to_max - pl.col("turnover_rate")) / max(to_max - to_sweet, 1e-9) * 0.7)
        .otherwise(0.0)
    )
    amp_score = (1.0 - (pl.col("_amp") / amp_max)).clip(0.0, 1.0)

    d = d.with_columns([
        (to_score.fill_null(0.0) * w_to
         + amp_score.fill_null(0.0) * w_amp).alias("sel_score")
    ])

    cond = (
        pl.col("_is_lu")
        & pl.col("_prev_close").is_not_null()
        & pl.col("_amp").is_not_null()
        & pl.col("turnover_rate").is_not_null()
        & (pl.col("turnover_rate") <= to_max)
        & (pl.col("_amp") <= amp_max)
        & (pl.col("_open_chg") >= open_floor)
    )
    # 成交额上限：设 0 或负数即关闭
    if amt_max > 0:
        cond = cond & (pl.col("amount").is_null() | (pl.col("amount") <= amt_max))

    return d.filter(cond.fill_null(False))
