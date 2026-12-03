"""抓取看门狗：进程被意外终止后自动重启。

为什么需要
----------
2026-12-02 23:50 的抓取进程被外部终止（stderr 为空、无错误记录、无黑名单），
停在 149/3606。若无人值守时再次发生，会白等一夜。本脚本每 5 分钟检查一次：

* 若无 ``bs_fetch_5m.py`` 进程在跑，且未完成 → 重启（抓取器本身支持断点续跑，
  已写入 parquet 的日期不会重抓，故重启无浪费）
* 若已完成（进度达到计划数）→ 记日志退出

用法：
    powershell -NoProfile -Command "Start-Process python -ArgumentList
      '-I','-X','utf8','scripts/bs_watchdog.py' -WindowStyle Hidden"

日志：``D:/TSP/打板/logs/bs_watchdog.log``
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "logs", "bs_watchdog.log")
SCRIPT = os.path.join(ROOT, "scripts", "bs_fetch_5m.py")
PROGRESS = r"D:\TSP\data_bs\minute5\_progress.json"
POLL = 300                # 检查间隔（秒）
MAX_RESTARTS = 20         # 防死循环
ARGS = ["--hold", "12", "--start", "2025-12-03"]


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def running() -> bool:
    """是否有 bs_fetch_5m.py 进程在跑（不含本脚本自身）。"""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Where-Object {$_.CommandLine -like '*bs_fetch_5m*'} | "
             "Measure-Object).Count"],
            capture_output=True, text=True, timeout=60)
        n = int((out.stdout or "0").strip() or 0)
        return n > 0
    except Exception as e:  # noqa: BLE001
        log(f"检查进程失败（按「在跑」处理，避免重复启动）：{e}")
        return True


def start() -> None:
    subprocess.Popen(
        [sys.executable, "-I", "-X", "utf8", SCRIPT, *ARGS],
        cwd=ROOT,
        stdout=open(os.path.join(ROOT, "logs", "bs_fetch_stdout.log"), "a",
                    encoding="utf-8"),
        stderr=open(os.path.join(ROOT, "logs", "bs_fetch_stderr.log"), "a",
                    encoding="utf-8"),
        creationflags=0x00000008,       # DETACHED_PROCESS
    )


def done() -> bool:
    """进度文件里已抓股票数是否达到计划（近似：>=3600）。"""
    if not os.path.exists(PROGRESS):
        return False
    try:
        d = json.load(open(PROGRESS, encoding="utf-8"))
        return len(d) >= 3600
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    log("看门狗启动")
    restarts = 0
    while True:
        if done():
            log("抓取已完成（进度文件达到计划数），看门狗退出")
            return
        if not running():
            if restarts >= MAX_RESTARTS:
                log(f"已重启 {restarts} 次，停止（请人工检查）")
                return
            restarts += 1
            log(f"未检测到抓取进程，第 {restarts} 次重启")
            start()
            time.sleep(30)
        time.sleep(POLL)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
