# -*- coding: utf-8 -*-
"""v6.6 参数与常量（设计文档 §6.6 参数状态表 / §4.4 派生字段 / §7.3.3 状态机）。

参数状态一律标注：``已定``（文档锁定）/ ``先验``（未校准）/ ``未定``。
凡未校准的参数，落盘报告中必须标注，不得当作已验证结论。
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

# ---------------------------------------------------------------- 路径
DATA = "D:/TSP/data"
ROOT = "D:/TSP/打板"
REPORTS = f"{ROOT}/reports"
TRACK = f"{ROOT}/track"

# ---------------------------------------------------------------- 交易日历 / 分钟轴
# 分钟序号 = hour*60 + minute。首根 bar 为 571（09:31），其 open 即 09:25 竞价价，
# volume 含集合竞价量（已用 kline_daily.volume 与分时累计量核对）。
MI_OPEN = 571          # 09:31
MI_1000 = 600          # 10:00 判定时点（R-31，已定）
MI_1430 = 870          # 14:30
MI_1450 = 890          # 14:50 尾盘硬边界（R-52，已定）
MI_1455 = 895          # 14:55（E2 旧版判定时点）
MI_CLOSE = 900         # 15:00

# ---------------------------------------------------------------- 涨跌幅限幅
PCT_MAIN = 0.10        # 主板
PCT_GEM = 0.20         # 创业板 300/301、科创板 688/689
PCT_ST = 0.05          # ST（主板）
GEM_PREFIX = ("300", "301", "688", "689")
# 排除北交所（§4.6）：30% 限幅不可比、竞价深度不足
BJ_PREFIX = ("920",)
NEW_STOCK_DAYS = 60    # §4.5 次新剔除：date - list_date < 60

# ---------------------------------------------------------------- 精度
PRICE_EPS = 0.011      # 分价位阶 0.01 的容差（浮点比较用）
LIMIT_EPS = 1e-9
# §8.1 一字判定用振幅比率（修 v5 的绝对价差 P-3）
AMP_STRICT = 0.002
AMP_NEAR = 0.01

# ---------------------------------------------------------------- 成本（§9.10）
COST_BUY_SLIP = 0.0010     # 买入滑点 0.10%
COST_SELL_SLIP = 0.0015    # 卖出滑点 0.15%（R-35）
COST_COMMISSION = 0.00025  # 佣金单边 0.025%
COST_STAMP = 0.0005        # 印花税（卖出）
COST_ROUND_TRIP = (COST_BUY_SLIP + COST_SELL_SLIP
                   + 2 * COST_COMMISSION + COST_STAMP)   # ≈ 0.35%
BREAK_EVEN_RET = COST_ROUND_TRIP

# ---------------------------------------------------------------- 入场（§7.1 / §7.2）
POOL_MIN_N = 25              # n_pool < 25 当日不选股
K_FRAC, K_MIN, K_MAX = 0.15, 5, 20
GAP_CAP = 0.07               # gap > 7% 放弃
GAP_Q_LOW, GAP_Q_HIGH = 0.20, 0.90
GAP_Q_MID70 = 0.70
EPS_DEEP, EPS_STD = -0.03, -0.01
EPS_OVERDRAFT = 0.02
F30_MIN = 0.03               # 竞价量能比下限
F30_STRONG = 0.05
ENV_THRESHOLD = 30.0         # 未定

# ---------------------------------------------------------------- 成交概率（§7.2.5 R-57）
QUEUE_DISCOUNT = 0.5         # 无封单数据时的排队折扣（先验，待 G22）
P_FILL_MIN = 0.2             # < 0.2 放弃
MC_DRAWS = 1000              # R-58 蒙特卡洛次数
N_SLOTS = 5                  # R-49 资金份数（先验）
SLOT_NOTIONAL = 1.0 / N_SLOTS

# ---------------------------------------------------------------- 持有（§7.3）
GRACE_MIN = 10               # 已定（R-38）
BREAK_MAX_CNT = 2            # 先验，待 G9e
BREAK_MAX_MIN = 30           # 先验，待 G9e
MAX_HOLD = 10                # 未定；连续封板豁免（R-50）

# ---------------------------------------------------------------- 评分（§6.3 / §6.4）
DIM_WEIGHTS = {              # 先验
    "D1_seal": 0.30,
    "D2_turn": 0.15,
    "D3_sector": 0.20,
    "D4_position": 0.10,
    "D5_character": 0.15,
    "D6_flow": 0.10,
}
DIM_INNER = {                # 维度内部权重；None 表示等权 z 均值
    "D3": {"F13": 0.35, "F14": 0.30, "F15": 0.20, "F16": 0.15},
    "D5": {"F21": 0.30, "F22": 0.45, "F23": 0.25},
}
U_SHAPE_P = 0.5              # 非单调因子目标分位（强先验，M3 前兜底）
F22_K = 3

# ---------------------------------------------------------------- 评估（§9）
IC_MIN = 0.03
IC_T_MIN = 2.0
IR_MIN = 0.30
IC_WIN_MIN = 0.55
NW_LAG = 5
BOOTSTRAP_N = 2000
TOP_KILL_PCT = 0.01
BREAKPOINT = "2020-08-24"    # 创业板改 20%（R-54）
SELL_FLY_A_MAX = 0.15
SELL_FLY_B_MAX = 0.10

EXIT_MODES = ("E0", "E0p", "E1", "E2", "E2a", "E2b", "E2c", "E3")
EXIT_LABELS = {
    "E0": "固定T+2收盘卖（基准，R-46）",
    "E0p": "固定T+1收盘卖（不可交易，仅参照）",
    "E1": "固定T+2开盘卖",
    "E2": "14:55条件持有（旧版）",
    "E2a": "10:00门槛，无炸板保护",
    "E2b": "10:00门槛+炸板立即卖",
    "E2c": "10:00门槛+炸板10分钟宽限+累计上限（默认）",
    "E3": "无条件持有至首次非涨停",
}


@dataclass(frozen=True)
class Cfg:
    """回测/状态机参数集合。默认值即文档先验。"""

    # 持有
    judge_mi: int = MI_1000
    tail_mi: int = MI_1450
    grace_min: int = GRACE_MIN
    break_max_cnt: int = BREAK_MAX_CNT
    break_max_min: int = BREAK_MAX_MIN
    max_hold: int = MAX_HOLD
    exempt_sealed: bool = True     # R-50 连续封板豁免 MAX_HOLD

    # 成交
    n_slots: int = N_SLOTS
    p_fill_min: float = P_FILL_MIN
    queue_discount: float = QUEUE_DISCOUNT

    # 成本
    buy_slip: float = COST_BUY_SLIP
    sell_slip: float = COST_SELL_SLIP
    commission: float = COST_COMMISSION
    stamp: float = COST_STAMP

    @property
    def cost(self) -> float:
        return self.buy_slip + self.sell_slip + 2 * self.commission + self.stamp

    def replace(self, **kw) -> "Cfg":
        return dataclasses.replace(self, **kw)


DEFAULT = Cfg()

# 参数状态表，报告里原样输出，避免未校准参数被当成结论
PARAM_STATUS = [
    ("判定时点", f"{MI_1000}", "已定"),
    ("尾盘硬边界", f"{MI_1450}", "已定"),
    ("炸板宽限 GRACE_MIN", f"{GRACE_MIN}", "已定"),
    ("炸板次数上限", f"{BREAK_MAX_CNT}", "先验，待 G9e"),
    ("炸板时长上限", f"{BREAK_MAX_MIN}", "先验，待 G9e"),
    ("QUEUE_DISCOUNT", f"{QUEUE_DISCOUNT}", "先验，待 G22"),
    ("p_fill 放弃阈值", f"{P_FILL_MIN}", "先验"),
    ("MAX_HOLD", f"{MAX_HOLD}", "未定（连续封板豁免）"),
    ("资金份数 N", f"{N_SLOTS}", "先验，待 G18"),
    ("单笔往返成本", f"{COST_ROUND_TRIP:.4%}", "假设"),
    ("env 门槛", f"{ENV_THRESHOLD}", "未定"),
    ("维度权重", "/".join(f"{v:.2f}" for v in DIM_WEIGHTS.values()), "先验"),
]
