"""探测 baostock 5 分钟数据的年份下限与单次长区间查询耗时。"""
import os
import time

import baostock as bs

LOG = r"D:\TSP\打板\logs\bs_probe.log"


def w(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def probe(code, start, end):
    t = time.time()
    rs = bs.query_history_k_data_plus(
        code, "date,time,open,close",
        start_date=start, end_date=end, frequency="5", adjustflag="3")
    n = 0
    first = last = None
    while rs.next():
        row = rs.get_row_data()
        if first is None:
            first = row[1]
        last = row[1]
        n += 1
    w(f"{code} {start}..{end} rows={n} err={rs.error_code} "
      f"first={first} last={last} {time.time() - t:.1f}s")


if __name__ == "__main__":
    open(LOG, "w").close()
    bs.login()
    for start, end in [
        ("2020-01-02", "2020-01-10"),
        ("2021-01-04", "2021-01-08"),
        ("2022-01-04", "2022-01-07"),
        ("2023-01-03", "2023-01-06"),
        ("2024-01-02", "2024-01-05"),
        ("2025-01-02", "2025-01-07"),
    ]:
        probe("sh.600000", start, end)
    bs.logout()
    w("DONE")
