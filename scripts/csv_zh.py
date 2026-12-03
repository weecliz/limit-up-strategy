# -*- coding: utf-8 -*-
"""CSV 中文表头与 UTF-8 BOM 输出工具。

规则（AGENTS.md 2.4）：
  所有面向用户的 CSV 一律中文列名 + UTF-8 with BOM。
  代码内部仍用英文列名计算，落盘前调用 write_csv_zh() 转换。

用法：
    from csv_zh import write_csv_zh
    write_csv_zh(df, "reports/20261201_xxx.csv")
"""
import polars as pl

# 标准列名映射：英文 -> 中文
COLUMN_ZH = {
    # 基础行情
    "symbol": "代码",
    "name": "名称",
    "code": "代码",
    "date": "日期",
    "pct": "涨幅%",
    "close": "收盘价",
    "open": "今开",
    "high": "今高",
    "low": "今低",
    "prev": "昨收",
    "prev_close": "昨收",
    "now": "现价",
    "amount": "成交额",
    "amount_yi": "成交额亿",
    "volume": "成交量",
    "turnover_rate": "换手率%",
    "turnover": "今日换手%",
    "amplitude": "振幅%",
    "amp_pct": "实际振幅%",
    "float_cap_yi": "流通市值亿",
    "gain_4d": "近4日涨幅%",

    # 涨停属性
    "consecutive_limit_ups": "连板数",
    "first_seal": "首封时间",
    "first_seal_min": "首封分钟序号",
    "last_seal_min": "末封分钟序号",
    "breaks": "炸板次数",
    "is_yizi": "是否一字板",
    "is_yizi_strict": "严格一字",
    "is_yizi_near": "近似一字",
    "is_st": "是否ST",

    # 题材
    "main_concept": "主线概念",
    "concept_lu_n": "概念涨停数",
    "concept_density": "概念密度",
    "c": "概念名称",
    "members": "成分股数",
    "lu_n": "涨停数",
    "density": "涨停密度",
    "concept_hot_cnt": "热门概念数",

    # 基本面
    "eps_basic": "每股收益",
    "roe": "ROE%",
    "revenue_yoy": "营收同比%",
    "net_income_yoy": "净利同比%",
    "gross_margin": "毛利率%",
    "debt_to_asset_ratio": "负债率%",
    "fund_risk": "基本面风险",

    # 龙虎榜
    "lhb_net_yi": "龙虎榜净买亿",
    "lhb_reason": "涨停原因",
    "lhb_seats": "游资席位",

    # 评分
    "s_time": "封板时间分",
    "s_break": "炸板分",
    "s_turn": "换手分",
    "s_board": "连板分",
    "s_concept": "题材分",
    "s_amt": "量能分",
    "score_raw": "原始评分",
    "score_ok": "可买池强度",
    "score": "强度评分",
    "tradable": "可买性",
    "verdict": "判定",

    # 收益
    "r_open": "次日开盘收益%",
    "r_close": "次日收盘收益%",
    "r_now": "现价收益%",
    "pct_right": "今日涨幅%",
    "gap_open_pct": "次日跳空%",
    "is_lianban": "是否连板",
    "ret_open_to_close": "开买收卖%",
    "ret_oc_close": "收盘总收益%",

    # 因子（验证脚本用）
    "rho": "秩相关",
    "n": "样本数",
    "grp": "分组",
    "qtile": "分位组",

    # ---- limitup v6.6 ----
    # 信号/交易
    "signal_date": "信号日",
    "buy_date": "买入日",
    "exit_date": "卖出日",
    "buy_px": "买入价",
    "sell_px": "卖出价",
    "buy_f": "买入复权因子",
    "sell_f": "卖出复权因子",
    "size": "仓位份数",
    "fill_weight": "成交权重",
    "p_fill": "成交概率",
    "fill_mode": "成交模式",
    "exit_reason": "卖出原因",
    "hold_days": "持有天数",
    "non_seal_days": "非封板天数",
    "break_cnt": "炸板次数",
    "break_min": "炸板时长分钟",
    "grace_recovered": "宽限内回封",
    "locked_days": "LOCKED天数",
    "locked_up_days": "LOCKED_UP天数",
    "minute_ok": "分钟线完整",
    "d0_loss": "D0不可卖损失",
    "ret_gross": "毛收益%",
    "ret_net": "净收益%",
    "drop_reason": "废弃原因",
    "score_pct": "池内分位%",

    # 入场逻辑
    "gap": "竞价涨幅%",
    "gap_hat": "预期涨幅%",
    "gap_q": "竞价涨幅分位",
    "eps": "预期差%",
    "f30": "首笔量能占比",
    "auction_amt_1": "竞价成交额",

    # 行情派生
    "raw_open": "不复权今开",
    "raw_close": "不复权收盘",
    "raw_high": "不复权今高",
    "raw_low": "不复权今低",
    "pre_raw_close": "不复权昨收",
    "limit_px": "涨停价",
    "limit_down_px": "跌停价",
    "limit_pct": "涨跌幅限制",
    "is_touched": "是否触板",
    "is_sealed": "是否封板",
    "in_pool": "是否入池",
    "pre_sealed": "昨日封板",
    "is_amp_strict": "严格一字振幅",
    "is_open_at_limit": "开盘即涨停",
    "strict_one_word": "严格一字板",
    "near_one_word": "近似一字板",
    "float_shares": "流通股本",
    "listing_date": "上市日期",
    "quote_ts": "行情时间戳",
    "consecutive_limit_downs": "连续跌停数",
    "f": "复权因子",

    # 前瞻字段
    "open_1": "次日今开",
    "close_1": "次日收盘",
    "high_1": "次日今高",
    "low_1": "次日今低",
    "open_2": "T+2今开",
    "close_2": "T+2收盘",
    "volume_1": "次日成交量",
    "amount_1": "次日成交额",
    "f_1": "次日复权因子",
    "f_2": "T+2复权因子",
    "limit_px_1": "次日涨停价",
    "limit_down_px_1": "次日跌停价",
    "sealed_1": "次日封板",
    "date_1": "次日日期",
    "date_2": "T+2日期",

    # 标签
    "L_fix": "次日开收%",
    "L_fix2": "T+2开收%",
    "L_tradable": "可交易收益%",

    # 归因/评估
    "IC": "IC",
    "IC_gap": "IC_竞价",
    "IC_gap_t": "IC_竞价_t",
    "IC_resid": "IC_残差",
    "IC_resid_t": "IC_残差_t",
    "IR": "IR",
    "5%分位%": "5%分位%",
    "95%分位%": "95%分位%",
    "D1_seal": "D1封板",
    "D2_turn": "D2换手",
    "D3_sector": "D3板块",
    "D4_position": "D4位置",
    "D5_character": "D5股性",
    "D6_flow": "D6资金",
}

# 枚举取值映射：列名 -> {英文值: 中文值}。只影响落盘展示，不影响计算。
VALUE_ZH = {
    "exit_reason": {
        "not_sealed_1000": "10:00未封板",
        "broke_beyond_grace": "炸板超宽限未回封",
        "break_cnt_limit": "炸板次数达上限",
        "break_min_limit": "炸板时长超限",
        "late_break": "尾盘炸板",
        "max_hold": "持有超上限",
        "locked": "跌停锁定",
        "data_end": "数据末日",
        "missing_bar": "缺少分钟线",
    },
    "fill_mode": {
        "auction": "竞价买入",
        "open_board": "开板买入",
        "none": "买不到",
    },
    "drop_reason": {
        "买不到（p_fill=0）": "买不到",
        "成交概率过低": "成交概率过低",
        "无竞价成交": "无竞价成交",
        "gap缺失": "gap缺失",
        "过弱-桶内20%": "过弱（桶内20%）",
        "赔率不足-gap过高": "赔率不足（gap过高）",
        "量能不足": "量能不足",
        "透支-eps>+2%": "透支（eps>+2%）",
        "深度预期差(1.5x)": "深度预期差(1.5x)",
        "标准预期差(1.0x)": "标准预期差(1.0x)",
        "未触发放行条件": "未触发放行条件",
        "份额不足": "份额不足",
    },
}


def to_zh(df: pl.DataFrame) -> pl.DataFrame:
    """把英文列名转成中文（处理重名），并把枚举取值也译成中文。"""
    seen, uniq = {}, []
    for c in df.columns:
        zh = COLUMN_ZH.get(c, c)
        if zh in seen:
            seen[zh] += 1
            uniq.append(f"{zh}_{seen[zh]}")
        else:
            seen[zh] = 0
            uniq.append(zh)
    out = df.rename(dict(zip(df.columns, uniq)))
    # 取值映射按**重命名后**的列名找（VALUE_ZH 的键可能是英文原列名）
    for col, mapping in VALUE_ZH.items():
        target = COLUMN_ZH.get(col, col)
        if target in out.columns and out.schema[target] == pl.Utf8:
            out = out.with_columns(
                pl.col(target).replace_strict(mapping, default=pl.col(target),
                                              return_dtype=pl.Utf8))
    return out


def write_csv_zh(df: pl.DataFrame, path: str) -> None:
    """写 CSV：中文列名 + UTF-8 with BOM（Excel 双击正常显示）。

    以 ``_`` 开头的列是内部中间列（调试/连接用），不落盘。
    """
    drop = [c for c in df.columns if c.startswith("_")]
    out = to_zh(df.drop(drop) if drop else df)
    out.write_csv(path)
    raw = open(path, "rb").read()
    if not raw.startswith(b"\xef\xbb\xbf"):
        open(path, "wb").write(b"\xef\xbb\xbf" + raw)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    df = pl.DataFrame({"symbol": ["600410.SH"], "name": ["华胜天成"],
                       "score": [81.9], "turnover_rate": [2.48]})
    write_csv_zh(df, "D:/TSP/打板/reports/_test_zh.csv")
    print("测试输出：", open("D:/TSP/打板/reports/_test_zh.csv", encoding="utf-8-sig").read().strip())
