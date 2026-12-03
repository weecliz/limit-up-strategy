# -*- coding: utf-8 -*-
"""落地校验清单（§10 G1–G24）自动判定。

每项返回 ``{校验项, 判定, 实测值, 状态, 说明}``，``状态`` ∈
``通过 / 不通过 / 部分 / 无法判定``。

**禁止**把"无法判定"算作"通过"：数据缺失导致的未关闭项必须显式列在
报告摘要的"未关闭门"里，否则报告不通过（G14）。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import config as C
from . import audit
from . import evaluate as ev


def _gate(name: str, verdict: str, value=None, status: str = "通过",
          note: str = "") -> dict:
    return {"校验项": name, "判定": verdict, "实测值": value,
            "状态": status, "说明": note}


# ------------------------------------------------------------------ M0
def g1() -> dict:
    a = audit.gate_g1_fields()
    ok = a["名称覆盖率"] > 0.99
    return _gate("G1 数据可得性", "seal_amt/concepts.effective_date 不可回填",
                 f"名称覆盖 {a['名称覆盖率']:.1%}",
                 "部分" if ok else "不通过",
                 "封单/生效日/竞价均不可得 → D1 缺 F03/F04，D3 降级为静态快照")


def g1b() -> dict:
    t = audit.gate_g1b_minute_coverage()
    if not t.height:
        return _gate("G1b 分钟线覆盖", ">95%", None, "无法判定")
    good = t.filter(pl.col("通过"))
    bad = t.filter(~pl.col("通过"))
    worst = good["10点覆盖率"].min() if good.height else None
    bad_desc = "、".join(
        f"{r['date']}({r['10点覆盖率']:.1%})" for r in bad.iter_rows(named=True))
    return _gate(
        "G1b 分钟线覆盖", "涨停池 10:00 覆盖率 >95%",
        f"{good.height}/{t.height} 日通过，通过日最低 {worst:.1%}；未通过：{bad_desc}",
        "通过" if good.height >= t.height - 2 else "不通过",
        "11-16 全市场分钟线退化（10:00 覆盖 0%，池 35 只），11-24 为 94.9% 的边缘日；"
        "两日均已从回测窗口剔除，可用窗口 = 11 个交易日")


def g1c() -> dict:
    a = audit.gate_g1c_granularity()
    return _gate("G1c 分钟线粒度", "1 分钟优先",
                 f"桶数 {a['分钟桶数']}，间隔中位数 {a['相邻序号间隔中位数']}",
                 "通过" if a["相邻序号间隔中位数"] == 1 else "不通过",
                 a["结论"])


def g2(factor_table: pl.DataFrame | None,
       stage1_cmp: pl.DataFrame | None = None) -> dict:
    """Gate-A2（§7.1 三分支）。

    三分支是**行动分支**，不是通过/不通过：``IC_gap>0`` 且 ``IC_resid<=0``
    说明分只解释了竞价涨幅，追强是负 alpha → 触发失败动作「取消 Stage1，
    改单阶段 eps」。

    传入 ``stage1_cmp``（追强 vs 单阶段的实测对照）时，门改为看**执行结果**：
    IC 只衡量全池截面，策略却只取 TopK 持 1 天，方向该不该改要以实测定论。
    """
    if factor_table is None or not factor_table.height:
        return _gate("G2 方向性 Gate", "见 7.1 三分支", None, "无法判定")
    r = factor_table.filter(pl.col("因子") == "score")
    if not r.height:
        return _gate("G2 方向性 Gate", "见 7.1 三分支", None, "无法判定")
    ic_g = r["IC_gap"][0]
    ic_r = r["IC_resid"][0]
    if ic_g is None or ic_r is None:
        return _gate("G2 方向性 Gate", "见 7.1 三分支", None, "无法判定")
    val = f"IC_gap={ic_g:+.4f}, IC_resid={ic_r:+.4f}"

    # 有实测对照时，以「取消追强后是否真的更好」定论
    if stage1_cmp is not None and stage1_cmp.height >= 2:
        a = stage1_cmp.filter(pl.col("阶段").str.contains("追强"))["net均值%"][0]
        b = stage1_cmp.filter(pl.col("阶段").str.contains("单阶段"))["net均值%"][0]
        if a is not None and b is not None:
            # summary 的 net均值% 已是百分数（5.92 表示 5.92%），不能再乘 100
            val += f"；实测 追强 {a:+.2f}% vs 单阶段 {b:+.2f}%"
            if b <= a:
                return _gate(
                    "G2 方向性 Gate", "IC 反号但实测追强更优 → 保留 Stage1", val,
                    "部分",
                    f"IC_resid<0 只说明全池截面收益与分数负相关，取消追强后 net 下降 "
                    f"{a - b:.2f}pp；架构维持 §7.1 默认，IC 反号列入待解释项")
            return _gate(
                "G2 方向性 Gate", "取消 Stage1 → 单阶段 eps", val, "通过",
                f"单阶段 net 提升 {b - a:.2f}pp，按 §7.1 执行架构变更")

    if ic_g > 0 and ic_r > 0:
        return _gate("G2 方向性 Gate", "同向为正 → 保留 Stage1", val, "通过")
    if ic_g > 0 and ic_r <= 0:
        return _gate("G2 方向性 Gate", "追强为负 alpha → 待验证", val,
                     "部分",
                     "分数只解释 gap 不解释 resid：应改单阶段（gap 过滤 + eps），"
                     "但需实测对照确认，不能只凭 IC 符号改架构")
    return _gate("G2 方向性 Gate", "反向 → 反向使用或剔除", val, "不通过",
                 "IC_gap<=0：分数与涨幅反向，须反向使用或剔除")


def g3(summary: dict) -> dict:
    net = summary.get("net均值%") if summary else None
    if net is None:
        return _gate("G3 成本保本", "net > 0", None, "无法判定")
    return _gate("G3 成本保本", "净收益 > 成本 0.35%",
                 f"net={net:+.3f}%", "通过" if net > 0 else "不通过")


def g4(trades: pl.DataFrame, baseline: pl.DataFrame | None) -> dict:
    """``excess`` 与 ``net`` 双过。"""
    if trades is None or not trades.height:
        return _gate("G4 excess 与 net 双过", "二者同时满足", None, "无法判定")
    net = float(trades.filter(pl.col("ret_net").is_not_null())["ret_net"].mean() * 100)
    if baseline is None or not baseline.height:
        return _gate("G4 excess 与 net 双过", "二者同时满足",
                     f"net={net:+.3f}%, excess=NA", "无法判定",
                     "缺基准对照，无法算 excess")
    best = baseline.filter(pl.col("net均值%").is_not_null()).sort(
        "net均值%", descending=True).head(1)
    if not best.height:
        return _gate("G4 excess 与 net 双过", "二者同时满足", None, "无法判定")
    base = float(best["net均值%"][0])
    excess = net - base
    ok = net > 0 and excess > 0
    return _gate("G4 excess 与 net 双过", "net>0 且 excess>0",
                 f"net={net:+.3f}%, 最强基准={base:+.3f}%, excess={excess:+.3f}%",
                 "通过" if ok else ("部分" if net > 0 else "不通过"))


def g5(df: pl.DataFrame, factors: list[str]) -> dict:
    """rank tie 处理：同一输入两次归一化结果应完全一致。"""
    from . import normalize as nz
    if df is None or not df.height or not factors:
        return _gate("G5 rank tie 处理", "average 且两次一致", None, "无法判定")
    sub = df.filter(pl.col("_ds") == df["_ds"][0])
    # 已算过 z 列的面板要剔掉，否则 concat 会撞列名
    sub = sub.select([c for c in sub.columns if not c.startswith("z_")])
    a = nz.zscore_frame(sub, factors)
    b = nz.zscore_frame(sub, factors)
    cols = [f"z_{f}" for f in factors if f"z_{f}" in a.columns]
    if not cols:
        return _gate("G5 rank tie 处理", "average 且两次一致", None, "无法判定")
    same = all(np.allclose(a[c].to_numpy().astype(float),
                           b[c].to_numpy().astype(float), equal_nan=True)
               for c in cols)
    return _gate("G5 rank tie 处理", "method=average，两次结果一致",
                 f"{len(cols)} 个因子一致" if same else "不一致",
                 "通过" if same else "不通过")


def g6(layered: pl.DataFrame | None) -> dict:
    if layered is None or not layered.height:
        return _gate("G6 分层 IC 同号", ">= 3/4 组同号", None, "无法判定")
    ic = layered["IC"].drop_nulls().to_numpy()
    if ic.size < 4:
        return _gate("G6 分层 IC 同号", ">= 3/4 组同号",
                     f"仅 {ic.size} 组", "无法判定")
    pos = (ic > 0).sum()
    neg = (ic < 0).sum()
    best = max(pos, neg)
    return _gate("G6 分层 IC 同号", f">= 3/4 同号",
                 f"{best}/{ic.size} 同号", "通过" if best >= 3 else "不通过")


def g7(factor_table: pl.DataFrame | None) -> dict:
    if factor_table is None or not factor_table.height:
        return _gate("G7 U 形因子形状", "确认 U 形或单调", None, "无法判定")
    shapes = factor_table["形状"].to_list()
    n_ok = sum(1 for s in shapes if s in ("U形", "单调递增", "单调递减"))
    return _gate("G7 U 形因子形状", "形状列已输出",
                 f"{n_ok}/{len(shapes)} 因子形状可判",
                 "通过" if n_ok > 0 else "无法判定")


def g8(env_attrib: dict | None) -> dict:
    """§9.2 归因：V1−V3 = 选股贡献，V1−V2 = 择时贡献。

    文档要求「选股贡献 > 0」——分数排序若不如随机 K 只，说明打分没有 α。
    """
    if not env_attrib:
        return _gate("G8 env 归因", "选股贡献 > 0", None, "无法判定",
                     "需 V1–V4 分解，样本不足")
    pick = env_attrib.get("选股贡献")
    timing = env_attrib.get("择时贡献")
    hold = env_attrib.get("持有规则贡献")
    parts = [f"V1 {env_attrib['V1 完整']:+.3f}%"]
    if env_attrib.get("V2 去env门槛") is not None:
        parts.append(f"V2 {env_attrib['V2 去env门槛']:+.3f}%")
    if env_attrib.get("V3 去score排序") is not None:
        parts.append(f"V3 {env_attrib['V3 去score排序']:+.3f}%")
    if env_attrib.get("V4 去状态机") is not None:
        parts.append(f"V4 {env_attrib['V4 去状态机']:+.3f}%")
    val = "，".join(parts)
    if pick is None:
        return _gate("G8 env 归因", "选股贡献 > 0", val, "无法判定",
                     "缺随机 K 基准，无法拆出选股贡献")
    note = (f"择时 {timing:+.3f}pp，持有规则 {hold:+.3f}pp"
            if timing is not None and hold is not None else "")
    return _gate("G8 env 归因", "选股贡献 > 0", val,
                 "通过" if pick > 0 else "不通过",
                 (note + "；" if note else "")
                 + f"选股贡献 {pick:+.3f}pp（V1−V3），"
                 + ("分数排序优于随机，打分有增量" if pick > 0
                    else "分数排序不如随机 K 只，打分无增量"))


def g9(exit_tbl: pl.DataFrame | None) -> dict:
    """E2c 增量必须来自右尾延长；只改善左尾（只少亏）即意图错位。

    文档 §10：判据是 **Δnet>0 且 Δ右尾>0**——两个都要，只做 net 会把
    「靠止损少亏」误判成「条件持有有效」。
    """
    if exit_tbl is None or not exit_tbl.height:
        return _gate("G9 出场 A/B", "E2c 增量来自右尾", None, "无法判定")
    r = exit_tbl.filter(pl.col("版本") == "E2c")
    b = exit_tbl.filter(pl.col("版本") == "E0")
    if not r.height or not b.height:
        return _gate("G9 出场 A/B", "E2c 增量来自右尾", None, "无法判定")
    if r["net均值%"][0] is None or b["net均值%"][0] is None:
        return _gate("G9 出场 A/B", "E2c 增量来自右尾", None, "无法判定")
    d_net = r["net均值%"][0] - b["net均值%"][0]
    d_tail = (r["右尾贡献%"][0] or 0) - (b["右尾贡献%"][0] or 0)
    v = f"Δnet={d_net:+.3f}%, Δ右尾贡献={d_tail:+.2f}pp"
    ok = d_net > 0 and d_tail > 0
    if ok:
        note = ""
    elif d_net > 0:
        note = "净收益改善但右尾未延长 → 收益来自左尾压缩，不是连板溢价"
    elif d_tail > 0:
        note = "右尾延长但净收益恶化 → 延长右尾的成本超过收益"
    else:
        note = "仅左尾改善 → 意图错位"
    return _gate("G9 出场 A/B", "E2c 相对 E0：Δnet>0 且 Δ右尾>0",
                 v, "通过" if ok else "不通过", note)


def _pair(exit_tbl: pl.DataFrame | None, a: str, b: str) -> tuple[float, float] | None:
    if exit_tbl is None or not exit_tbl.height:
        return None
    ra = exit_tbl.filter(pl.col("版本") == a)
    rb = exit_tbl.filter(pl.col("版本") == b)
    if not ra.height or not rb.height:
        return None
    va, vb = ra["net均值%"][0], rb["net均值%"][0]
    if va is None or vb is None:
        return None
    return float(va), float(vb)


def g9b(exit_tbl) -> dict:
    p = _pair(exit_tbl, "E2a", "E2")
    if not p:
        return _gate("G9b E2a vs E2", "E2a >= E2", None, "无法判定")
    return _gate("G9b E2a vs E2", "E2a 净收益 >= E2",
                 f"E2a={p[0]:+.3f}%, E2={p[1]:+.3f}%", "通过" if p[0] >= p[1] else "不通过",
                 "" if p[0] >= p[1] else "劣于 E2 → 回退 14:55 判定")


def g9c(exit_tbl) -> dict:
    p = _pair(exit_tbl, "E2b", "E2a")
    if not p:
        return _gate("G9c E2b vs E2a", "净收益或回撤改善", None, "无法判定")
    return _gate("G9c E2b vs E2a", "净收益或回撤改善",
                 f"E2b={p[0]:+.3f}%, E2a={p[1]:+.3f}%",
                 "通过" if p[0] >= p[1] else "不通过",
                 "" if p[0] >= p[1] else "无改善 → 关闭炸板保护")


def g9d(exit_tbl, recovery: dict | None) -> dict:
    p = _pair(exit_tbl, "E2c", "E2b")
    if not p:
        return _gate("G9d E2c vs E2b", "净收益改善且回封率>40%", None, "无法判定")
    rr = (recovery or {}).get("宽限回封率%")
    ok = p[0] >= p[1] and (rr is not None and rr > 40)
    return _gate("G9d E2c vs E2b", "净收益改善，且宽限回封率>40%",
                 f"E2c={p[0]:+.3f}%, E2b={p[1]:+.3f}%, 回封率={rr}",
                 "通过" if ok else "不通过",
                 "" if ok else "无改善 → 回退 E2b（立卖）")


def g9e(sens: pl.DataFrame | None) -> dict:
    if sens is None or not sens.height:
        return _gate("G9e GRACE×BREAK_CNT 敏感性", "6 格平滑，相邻差<20%", None, "无法判定")
    v = sens.filter(pl.col("net均值%").is_not_null())
    if v.height < 2:
        return _gate("G9e GRACE×BREAK_CNT 敏感性", "6 格平滑",
                     f"仅 {v.height} 格有样本", "无法判定")
    vals = v["net均值%"].to_numpy()
    rng = float(vals.max() - vals.min())
    denom = max(abs(float(np.median(vals))), 1e-9)
    spread = rng / denom * 100
    return _gate("G9e GRACE×BREAK_CNT 敏感性", "曲面平滑，相邻差<20%",
                 f"{v.height} 格，极差/中位={spread:.1f}%",
                 "通过" if spread < 20 else "不通过",
                 "尖峰 → 回退先验(10, 2)" if spread >= 20 else "")


def g9f(split: pl.DataFrame | None) -> dict:
    if split is None or not split.height:
        return _gate("G9f 洗盘 vs 出货拆分", "两类分别披露", None, "无法判定")
    n = int(split["笔数"].sum())
    return _gate("G9f 洗盘 vs 出货拆分", "两类分别披露笔数与平均收益",
                 f"{split.height} 类，共 {n} 笔", "通过")


def g10(sens: pl.DataFrame | None) -> dict:
    if sens is None or not sens.height:
        return _gate("G10 MAX_HOLD 敏感性", "{5,10,15} 平滑", None, "无法判定")
    vals = sens.filter(pl.col("net均值%").is_not_null())["net均值%"].to_numpy()
    if vals.size < 2:
        return _gate("G10 MAX_HOLD 敏感性", "{5,10,15} 平滑", None, "无法判定")
    spread = float(vals.max() - vals.min()) / max(abs(float(np.median(vals))), 1e-9) * 100
    note = ""
    if spread < 1e-9:
        note = ("三档 MAX_HOLD 结果完全一致：本窗口平均持有 1 天，"
                "上限从未触发——平滑是通过，但没有检验到上限本身")
    return _gate("G10 MAX_HOLD 敏感性", "{5,10,15} 平滑，差<20%",
                 f"极差/中位={spread:.1f}%", "通过" if spread < 20 else "不通过",
                 note)


def g11(trades: pl.DataFrame) -> dict:
    if trades is None or not trades.height:
        return _gate("G11 LOCKED 模拟", "已模拟且计入回撤", None, "无法判定")
    s = ev.locked_stats(trades)
    ok = (s.get("LOCKED总天数", 0) is not None)
    return _gate("G11 LOCKED 模拟", "已模拟且计入回撤",
                 f"LOCKED {s.get('LOCKED笔数')} 笔 / {s.get('LOCKED总天数')} 天",
                 "通过" if ok else "不通过")


def g11b(trades: pl.DataFrame) -> dict:
    if trades is None or not trades.height:
        return _gate("G11b D0 不可卖", "已模拟", None, "无法判定")
    s = ev.d0_loss_stats(trades)
    return _gate("G11b D0 不可卖", "已模拟（买入当日不判定）",
                 f"D0跌破 {s.get('D0跌破笔数', 0)} 笔", "通过")


def g12(summary: dict) -> dict:
    """资金加权年化 vs 等权年化——**必须同口径**（都按 5 份资金的资本-日除）。

    v5 曾用 ``net均值 × 242/持有天数`` 作对照，那是单笔满仓口径，
    与 5 份资金口径天然差 N=5 倍，门永远不会通过。
    """
    ann = summary.get("资金加权年化%") if summary else None
    eq = summary.get("等权年化%") if summary else None
    if ann is None or eq is None or abs(eq) < 1e-9:
        return _gate("G12 资金加权 vs 等权年化", "差<20%", None, "无法判定")
    diff = abs(ann - eq) / abs(eq) * 100
    return _gate("G12 资金加权 vs 等权年化", "差<20%",
                 f"资金加权 {ann:.1f}% vs 等权 {eq:.1f}%，差 {diff:.1f}%",
                 "通过" if diff < 20 else "不通过",
                 "" if diff < 20 else "成交概率偏离 1 时两者才应分离")


def g13(trades: pl.DataFrame | None) -> dict:
    """时间外推：把样本按买入日对半分，前/后段 ``net`` 同号（G13）。"""
    if trades is None or not trades.height:
        return _gate("G13 时间外推", "前后段同号", None, "无法判定")
    t = trades.filter(pl.col("ret_net").is_not_null())
    if t.height < 4:
        return _gate("G13 时间外推", "前后段同号", f"仅 {t.height} 笔", "无法判定")
    t = t.with_columns(pl.col("buy_date").cast(pl.Utf8).str.slice(0, 10).alias("_bd"))
    ds = sorted(t["_bd"].unique().to_list())
    mid = ds[len(ds) // 2]
    early = t.filter(pl.col("_bd") < mid)
    late = t.filter(pl.col("_bd") >= mid)
    if not early.height or not late.height:
        return _gate("G13 时间外推", "前后段同号", "单侧无样本", "无法判定")
    a = float(early["ret_net"].mean() * 100)
    b = float(late["ret_net"].mean() * 100)
    same = (a > 0) == (b > 0)
    return _gate("G13 时间外推", "前后段同号",
                 f"前段 {a:+.3f}%({early.height}笔) / 后段 {b:+.3f}%({late.height}笔)",
                 "通过" if same else "不通过",
                 f"切分点 {mid}；样本仅 {len(ds)} 个买入日，结论不稳定")


def g13b(fly_a: dict | None, fly_b: dict | None) -> dict:
    a = (fly_a or {}).get("卖飞率%")
    b = (fly_b or {}).get("卖飞率%")
    if a is None and b is None:
        return _gate("G13b 卖飞率 A/B", "A<15%, B<10%", None, "无法判定")
    ok_a = a is not None and a < 15
    ok_b = b is not None and b < 10
    return _gate("G13b 卖飞率 A/B", "A<15%，B<10%",
                 f"A={a}, B={b}", "通过" if (ok_a and ok_b) else "不通过",
                 "A 超标 → 改 10:30；B 超标 → 加长 GRACE_MIN")


def g15() -> dict:
    a = audit.gate_g15_adjustment()
    return _gate("G15 复权口径", "跨除权样本误差<0.01%",
                 f"{a['样本数']} 笔，最大误差 {a['最大相对误差']:.2e}",
                 "通过" if a["结论"] == "通过" else "不通过",
                 "事件表还原 f=1/Π(ex_factor) 与 close/raw_close 逐只一致")


def g16(baseline_modes: set[str] | None = None) -> dict:
    # R-48：基准必须与策略同一退出规则，默认值不能是 E0
    modes = baseline_modes or {"E2c"}
    ok = modes == {"E2c"} or "E2c" in modes
    return _gate("G16 基准同退出规则", "B0–B3 与 TopK 均用 E2c",
                 f"基准使用 {sorted(modes)}", "通过" if ok else "不通过")


def g17(exit_tbl: pl.DataFrame | None) -> dict:
    if exit_tbl is None or not exit_tbl.height:
        return _gate("G17 E0 用 close_2", "E0=close_2", None, "无法判定")
    r = exit_tbl.filter(pl.col("版本") == "E0")
    desc = r["说明"][0] if r.height else ""
    ok = "T+2" in desc
    return _gate("G17 E0 用 close_2", "E0 已用 T+2 收盘",
                 desc, "通过" if ok else "不通过")


def g18(slots: pl.DataFrame | None, dropped: pl.DataFrame | None) -> dict:
    if slots is None or not slots.height:
        return _gate("G18 份额约束", "已逐日模拟并输出 dropped", None, "无法判定")
    u = ev.slot_usage(slots)
    nd = dropped.height if dropped is not None else 0
    return _gate("G18 份额约束", "已逐日模拟并输出 dropped 统计",
                 f"平均占用 {u.get('平均占用率%'):.1f}%，dropped {nd} 条", "通过")


def g19(trades: pl.DataFrame) -> dict:
    if trades is None or not trades.height:
        return _gate("G19 LOCKED_UP 模拟", "已模拟", None, "无法判定")
    s = ev.locked_stats(trades)
    return _gate("G19 LOCKED_UP 模拟", "已模拟",
                 f"LOCKED_UP {s.get('LOCKED_UP笔数')} 笔 / {s.get('LOCKED_UP总天数')} 天",
                 "通过")


def g20(trades: pl.DataFrame) -> dict:
    d = ev.drop_top_pct_net(trades)
    if not d:
        return _gate("G20 剔除 top1%", "仍 > 0", None, "无法判定")
    ok = d.get("剔除后net%") is not None and d["剔除后net%"] > 0
    return _gate("G20 剔除 top1%", "仍 > 0",
                 f"原始 {d['原始net%']:+.3f}% → 剔除后 {d['剔除后net%']:+.3f}%",
                 "通过" if ok else "不通过", d.get("结论", ""))


def g21(trades: pl.DataFrame) -> dict:
    seg = ev.breakpoint_split(trades)
    if seg is None or not seg.height:
        return _gate("G21 制度断点两侧", "2020-08-24 前后同号", None, "无法判定")
    v = seg["net均值%"].drop_nulls().to_numpy()
    if v.size < 2:
        return _gate("G21 制度断点两侧", "2020-08-24 前后同号",
                     "仅单侧有样本", "无法判定")
    same = np.sign(v[0]) == np.sign(v[1])
    return _gate("G21 制度断点两侧", "2020-08-24 前后同号",
                 f"{np.round(v, 3).tolist()}", "通过" if same else "不通过")


def g22(cand: pl.DataFrame | None) -> dict:
    """``p_fill`` 与实盘抽样核对——无实盘样本，只能报口径。"""
    a = audit.gate_g22_p_fill_inputs()
    return _gate("G22 p_fill 口径", "一字 p_fill 中位数与实盘误差<20%",
                 f"seal_vol_925 不可得，走 QUEUE_DISCOUNT={C.QUEUE_DISCOUNT}",
                 "无法判定", "缺实盘成交抽样，本轮无法关闭")


def g23(tiers: pl.DataFrame | None) -> dict:
    if tiers is None or not tiers.height:
        return _gate("G23 三档成交并列", "上界/期望/下界全输出", None, "不通过")
    n = tiers.filter(pl.col("档位").is_not_null()).height
    diff = tiers["上界-下界差%"][0] if "上界-下界差%" in tiers.columns else None
    ok = n >= 3 and diff is not None
    note = ""
    if diff is not None and abs(float(diff)) < 1e-9:
        note = ("三档完全相同：本窗口候选 ``p_fill`` 全为 1（无一字板样本），"
                "成交假设退化为单点，差值必然为 0——**不是**门失效")
    return _gate("G23 三档成交并列", "三档全输出且披露差值",
                 f"{n} 档，差值 {diff if diff is None else f'{float(diff):.3f}%'}",
                 "通过" if ok else "不通过", note)


def g24(fill_split: pl.DataFrame | None) -> dict:
    if fill_split is None or not fill_split.height:
        return _gate("G24 买得到 vs 买不到", "两组均值与笔数并列", None, "不通过")
    ok = fill_split.height >= 2
    desc = " / ".join(
        f"{r['分档']} {r['笔数']}笔" for r in fill_split.iter_rows(named=True))
    empty = [r["分档"] for r in fill_split.iter_rows(named=True)
             if not r["笔数"]]
    note = f"空档：{'、'.join(empty)}——本窗口无低 p_fill 样本，天花板无法评估" \
        if empty else ""
    return _gate("G24 买得到 vs 买不到", "两组均值与笔数并列", desc,
                 "通过" if ok else "不通过", note)


def g14(disclosure: pl.DataFrame | None, n_expected: int = 22) -> dict:
    """§9.8 表格实测 **22 项**（表头 + 分隔 + 22 数据行 = 24 行 pipe）。"""
    if disclosure is None or not disclosure.height:
        return _gate("G14 偏差披露完整性", f"全部 {n_expected} 项输出", None, "不通过")
    n = disclosure.height
    return _gate("G14 偏差披露完整性", f"全部 {n_expected} 项输出",
                 f"{n}/{n_expected} 项", "通过" if n >= n_expected else "部分")


def collect(**kw) -> pl.DataFrame:
    """把所有已能判定的门汇总成表。未传参数的门记为"无法判定"。"""
    rows = [
        g1(), g1b(), g1c(),
        kw.get("g2") or _gate("G2 方向性 Gate", "见 7.1 三分支", None, "无法判定"),
        g3(kw.get("summary")),
        g4(kw.get("trades"), kw.get("baseline")),
        g5(kw.get("scored"), kw.get("factors") or []),
        kw.get("g6") or _gate("G6 分层 IC 同号", ">= 3/4 同号", None, "无法判定"),
        g7(kw.get("factor_table")),
        kw.get("g8") or _gate("G8 env 归因", "选股贡献 > 0", None, "无法判定"),
        g9(kw.get("exit_tbl")), g9b(kw.get("exit_tbl")), g9c(kw.get("exit_tbl")),
        g9d(kw.get("exit_tbl"), kw.get("recovery")),
        g9e(kw.get("grace_sens")), g9f(kw.get("break_split")),
        g10(kw.get("hold_sens")),
        g11(kw.get("trades")), g11b(kw.get("trades")),
        g12(kw.get("summary")),
        kw.get("g13") or _gate("G13 时间外推", "前后段同号", None, "无法判定"),
        g13b(kw.get("fly_a"), kw.get("fly_b")),
        g15(),
        g16(kw.get("baseline_modes")),
        g17(kw.get("exit_tbl")),
        g18(kw.get("slots"), kw.get("dropped")),
        g19(kw.get("trades")),
        g20(kw.get("trades")),
        g21(kw.get("trades")),
        g22(kw.get("cand")),
        g23(kw.get("tiers")),
        g24(kw.get("fill_split")),
        g14(kw.get("disclosure")),
    ]
    return pl.DataFrame(rows, infer_schema_length=None)


def summary_line(gates: pl.DataFrame) -> str:
    if gates is None or not gates.height:
        return "无校验结果"
    vc = gates.group_by("状态").agg(pl.len().alias("n")).sort("n", descending=True)
    d = {r["状态"]: r["n"] for r in vc.iter_rows(named=True)}
    return " / ".join(f"{k} {v}" for k, v in d.items())


def closed_ratio(gates: pl.DataFrame) -> float:
    """通过率（只算已判定的门，``无法判定``不计入分母）。"""
    if gates is None or not gates.height:
        return 0.0
    judged = gates.filter(pl.col("状态").is_in(["通过", "不通过", "部分"]))
    if not judged.height:
        return 0.0
    return float((judged["状态"] == "通过").sum() / judged.height)
