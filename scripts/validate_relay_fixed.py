# -*- coding: utf-8 -*-
"""验证 custom_mainline_leader_relay.py（修复版）的真实收益。

背景：该策略原版是 polars_expr + 负权重 scoring（turnover_rate: -0.30，权重和 0.4），
引擎硬校验要求权重全正且和为 1.0，所以策略从未被加载过（策略库 11 个 custom 里没有它）。
另有 leader_only / avoid_climax / avoid_ebb 三个参数声明了但 filter() 从未使用。

修复内容：
1. scoring 改为 {"consecutive_limit_ups": 0.75, "turnover_rate": 0.25}（全正、和为 1）
2. 后端改 python_history_legacy + filter_history，从而能做 cross-section 计算
3. 龙头口径改为「当日全场最高板」——策略内可算，不依赖 mainline_history
4. leader_only 真实现（原来没实现）
5. avoid_climax/avoid_ebb 删除（phase 读不到），换成 mkt_limitup_max 近似（默认关闭）

用法：python -I scripts/validate_relay_fixed.py

关键口径说明（不处理会严重高估）：
- 必须应用 META.basic_filter 里的 amount_min=1e8。不应用时均值会从 +4.04% 虚高到 +7.77%。
- 必须做持仓去重。同一只票连续多日都是「全场最高板」，否则同一段行情被重复计入
  （实测 2214 笔 → 去重后 989 笔，均值从 +10.86% 降到 +7.77%）。
"""
import importlib.util
import polars as pl
from pathlib import Path

D = Path("D:/TSP/data")
STRATEGY = D / "strategies/custom/custom_mainline_leader_relay.py"

spec = importlib.util.spec_from_file_location("m", STRATEGY)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

COLS = ["symbol", "date", "open", "high", "low", "close", "amount",
        "turnover_rate", "consecutive_limit_ups"]
ds = sorted(p.name.split("=")[1] for p in (D / "kline_daily_enriched").iterdir()
            if p.name.startswith("date="))
k = pl.concat([pl.read_parquet(D / "kline_daily_enriched" / f"date={d}" / "part.parquet",
                               columns=COLS) for d in ds])
k = k.filter(~pl.col("symbol").str.ends_with(".BJ")).sort(["symbol", "date"])
inst = pl.read_parquet(D / "instruments/instruments.parquet").select(["symbol", "name", "float_shares"])
k = k.join(inst, on="symbol", how="left")
k = k.with_columns(pl.col("name").str.contains("ST").fill_null(False).alias("_st"))
k = k.filter(~pl.col("_st")).drop(["name", "_st"])

base = {p["id"]: p["default"] for p in m.META["params"]}
by_sym = {}
for g in k.partition_by("symbol", maintain_order=True):
    by_sym[g["symbol"][0]] = g


def sim(sel):
    """T+1 开盘买，持到断板（收盘不再涨停）当日收盘卖，最长 10 天，持仓不重叠。"""
    recs = []
    for sym in sel["symbol"].unique().to_list():
        sigs = set(str(x)[:10] for x in sel.filter(pl.col("symbol") == sym)["date"].to_list())
        g = by_sym.get(sym)
        if g is None:
            continue
        dts = [str(x)[:10] for x in g["date"].to_list()]
        last = -1
        for i, d_ in enumerate(dts):
            if d_ not in sigs or i <= last:
                continue
            if i + 1 >= len(dts):
                continue
            e = g["open"][i + 1]
            if not e or e <= 0:
                continue
            held, xp, j = 0, None, i + 1
            while j < len(dts) and held < m.MAX_HOLD_DAYS:
                held += 1
                if (g["consecutive_limit_ups"][j] or 0) < 1:
                    xp = g["close"][j]
                    break
                j += 1
            if xp is None:
                xp = g["close"][min(j, len(dts) - 1)]
            if xp and xp > 0:
                recs.append((d_, (xp / e - 1) * 100))
                last = j
    return recs


def run(params, lab):
    out = m.filter_history(k, params)
    # 关键：应用 basic_filter，否则低估选股门槛、高估收益
    o = out.filter((pl.col("amount") >= 1e8) & (pl.col("close") >= 2) & (pl.col("close") <= 500))
    recs = sim(o)
    if not recs:
        print("%-36s 无样本" % lab)
        return None
    r = pl.Series("r", [x[1] for x in recs])
    neg = r.filter(r < 0)
    pl_ratio = abs(r.filter(r > 0).mean() / neg.mean()) if neg.len() else 0
    print("%-36s n=%-5d 均值%+.2f%% 中位%+.2f%% 胜率%.1f%% 盈亏比%.2f" % (
        lab, r.len(), r.mean(), r.median(), (r > 0).sum() / r.len() * 100, pl_ratio))
    return recs, r


print("=" * 78)
print("1) 静态检查")
print("   backend =", m.EXECUTION_BACKEND)
print("   scoring =", m.META["scoring"], " 和 =", sum(m.META["scoring"].values()))
neg_w = [k_ for k_, v in m.META["scoring"].items() if v < 0]
print("   负权重:", neg_w if neg_w else "无")
assert m.EXECUTION_BACKEND == "python_history_legacy"
assert not neg_w, "scoring 不能有负权重"
assert abs(sum(m.META["scoring"].values()) - 1.0) < 1e-9, "权重和必须为 1.0"
fns = [n.name for n in __import__("ast").parse(STRATEGY.read_text(encoding="utf-8")).body
       if isinstance(n, __import__("ast").FunctionDef)]
assert "filter_history" in fns and "filter" not in fns, "只能定义 filter_history"

print("\n2) 默认参数（板>=2 & 全场最高板 & 额>=1亿）")
res = run(base, "默认")
if res:
    recs, r = res

    print("\n3) 参数敏感性")
    for lab, p in [("leader_only=False（不做龙头过滤）", {"leader_only": False}),
                   ("min_board=1", {"min_board": 1}),
                   ("min_board=3", {"min_board": 3}),
                   ("max_board=2（只要2板）", {"max_board": 2}),
                   ("turnover_max=15", {"turnover_max": 15}),
                   ("min_high_pos=0.99", {"min_high_pos": 0.99}),
                   ("mkt_limitup_max=150", {"mkt_limitup_max": 150})]:
        q = dict(base)
        q.update(p)
        run(q, lab)

    print("\n4) 分年度")
    yr = {}
    for d_, v in recs:
        yr.setdefault(int(d_[:4]), []).append(v)
    for y in sorted(yr):
        a = pl.Series("r", yr[y])
        if a.len() < 15:
            continue
        print("   %d n=%-4d 均值%+.2f%% 胜率%.1f%%" % (
            y, a.len(), a.mean(), (a > 0).sum() / a.len() * 100))

    print("\n5) 留出集（后 20% 交易日，参数未在此区间调整）")
    dts = sorted(set(str(x)[:10] for x in k["date"].to_list()))
    cut = dts[int(len(dts) * 0.8)]
    print("   切分点", cut)
    for lab, arr in [("搜索区前80%", [v for d_, v in recs if d_ < cut]),
                     ("留出区后20%", [v for d_, v in recs if d_ >= cut])]:
        a = pl.Series("r", arr)
        if a.len() == 0:
            continue
        print("   %-14s n=%-4d 均值%+.2f%% 胜率%.1f%%" % (
            lab, a.len(), a.mean(), (a > 0).sum() / a.len() * 100))

    print("\n6) 健壮性")
    print("   空表:", m.filter_history(k.head(0), {}).height, "行")
    print("   无 date 列:", m.filter_history(k.drop("date"), {}).height, "行")
