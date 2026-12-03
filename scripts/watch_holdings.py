# -*- coding: utf-8 -*-
"""持仓盯盘：华胜天成 + 拓维信息 + 云鼎科技 + 沈阳机床。

用法: python -I scripts/watch_holdings.py
"""
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")

# (名称, 代码, 市场, 成本)
HOLDINGS = [
    ("华胜天成", "600410", "sh", 19.862),
    ("拓维信息", "002261", "sz", 23.06),
    ("云鼎科技", "000409", "sz", 9.73),
    ("沈阳机床", "000410", "sz", 7.45),
]

# 关键位：(标的, 价位, 含义)
LEVELS = {
    "华胜天成": [(25.29, "涨停价"), (24.00, "今开-破位警戒"), (22.99, "昨收-转阴")],
    "拓维信息": [(27.71, "今日最低-开板警戒"), (27.91, "涨停价")],
    "云鼎科技": [(8.93, "昨收-转阴")],
    "沈阳机床": [(6.82, "今日最低-创新低")],
}


def quote(code, mkt):
    url = f"http://qt.gtimg.cn/q={mkt}{code}"
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://gu.qq.com/"}
    req = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(req, timeout=8).read().decode("gbk", "ignore")


def main():
    print(f"[{time.strftime('%H:%M:%S')}]")
    alerts = []
    for name, code, mkt, cost in HOLDINGS:
        try:
            f = quote(code, mkt).split("~")
        except Exception as e:
            print(f"  {name}: 取价失败 {e}")
            continue
        now, pc, op = float(f[3]), float(f[4]), float(f[5])
        hi, lo = float(f[33]), float(f[34])
        pct, turn = float(f[32]), float(f[38])
        pnl = (now / cost - 1) * 100
        print(f"  {name} {now:.2f} ({pct:+.2f}%) 盈亏{pnl:+.1f}% | "
              f"开{op:.2f} 高{hi:.2f} 低{lo:.2f} 换手{turn:.1f}%")

        for level, desc in LEVELS.get(name, []):
            if "破位" in desc and now < level:
                alerts.append(f"!!! {name} 跌破 {level}（{desc}）")
            elif "转阴" in desc and now < level:
                alerts.append(f"!! {name} 跌破 {level}（{desc}）")
            elif "开板" in desc and now < level:
                alerts.append(f"!! {name} 跌破 {level}（{desc}）")
            elif "创新低" in desc and now < level:
                alerts.append(f"!! {name} 创日内新低 {now:.2f}")

    print("  信号:", " | ".join(alerts) if alerts else "无异常")


if __name__ == "__main__":
    main()
