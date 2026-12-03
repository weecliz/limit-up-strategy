"""测 baostock 5 分钟单次请求的行数上限与分块耗时。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import baostock as bs

LOG = r"D:\TSP\打板\logs\bs_cap.log"
open(LOG, "w").close()


def w(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(m + "\n")


bs.login()
for start, end, label in [
    ("2020-01-02", "2020-03-31", "1季度"),
    ("2020-01-02", "2020-06-30", "半年"),
    ("2020-01-02", "2020-12-31", "1年"),
    ("2020-01-02", "2021-12-31", "2年"),
]:
    t = time.time()
    rs = bs.query_history_k_data_plus(
        "sh.600000", "date,time,close",
        start_date=start, end_date=end, frequency="5", adjustflag="3")
    n = 0
    while rs.next():
        n += 1
    w(f"{label} {start}..{end} rows={n} err={rs.error_code} {time.time()-t:.1f}s")
bs.logout()
w("DONE")
