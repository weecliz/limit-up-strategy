# -*- coding: utf-8 -*-
"""v6.6 涨停打板打分模型 —— 命令行入口。

用法
----
    # 跑默认窗口（分钟线可用的 11 个交易日）并落盘报告
    python -I -X utf8 scripts/limitup_v66.py run

    # 指定窗口与出场模式
    python -I -X utf8 scripts/limitup_v66.py run --days 2026-11-17,2026-11-20 --exit E0

    # 只跑数据审计（M0 门槛）
    python -I -X utf8 scripts/limitup_v66.py audit

    # 只跑校验门（需要先有完整链路，开销大）
    python -I -X utf8 scripts/limitup_v66.py gates
"""
from __future__ import annotations

import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

sys.stdout.reconfigure(encoding="utf-8")


def _parse_days(s: str | None) -> list[str] | None:
    if not s:
        return None
    return [x.strip() for x in s.split(",") if x.strip()]


def cmd_audit(_a) -> None:
    from limitup import audit
    r = audit.run_all()
    print("=== 数据可得性矩阵 ===")
    print(r["matrix"])
    print("\n=== 分钟线覆盖（G1b）===")
    print(r["g1b"])
    print(f"\n分钟线全覆盖日 {len(r['minute_full_days'])} 天：{r['minute_full_days']}")


def cmd_run(a) -> None:
    from limitup import report
    days = _parse_days(a.days) or report.usable_minute_days()
    if not days:
        print("没有可用的分钟线交易日，无法回测")
        return
    print(f"回测窗口：{days[0]} ~ {days[-1]}（{len(days)} 天）")
    R = report.build(days, lookback=a.lookback,
                     use_env_gate=not a.no_env, exit_mode=a.exit,
                     stage1=a.stage1)
    for k, v in report.write(R).items():
        print(f"  {k}: {v}")


def cmd_gates(a) -> None:
    from limitup import report
    days = _parse_days(a.days) or report.usable_minute_days()
    R = report.build(days, lookback=a.lookback, verbose=False)
    g = report._resolve_gates(R)
    print(g)
    from limitup import gates as gt
    print(f"\n{gt.summary_line(g)}；通过率 {gt.closed_ratio(g):.0%}")


def main() -> None:
    p = argparse.ArgumentParser(description="v6.6 涨停打板打分模型")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name, fn, help_ in (("run", cmd_run, "跑完整链路并落盘报告"),
                            ("audit", cmd_audit, "数据审计（M0）"),
                            ("gates", cmd_gates, "校验门（G1–G24）")):
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(func=fn)
        sp.add_argument("--days", help="逗号分隔的交易日，默认自动选取")
        sp.add_argument("--lookback", type=int, default=270,
                        help="日线回看天数（滚动因子需要 250 个交易日）")
        if name in ("run", "gates"):
            sp.add_argument("--exit", default="E2c",
                            choices=["E0", "E0p", "E1", "E2", "E2a", "E2b",
                                     "E2c", "E3"], help="出场规则")
            sp.add_argument("--stage1", default="score",
                            choices=["score", "eps"],
                            help="Stage1 选股：score=追强 TopK（§7.1 默认），"
                                 "eps=单阶段（G2 判追强负 alpha 时的替代方案）")
            sp.add_argument("--no-env", action="store_true",
                            help="关闭 env 情绪门槛")

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
