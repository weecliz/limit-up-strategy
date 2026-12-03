"""验证 ths_his.py：全流程解码 + 与 TSP 真值比对。"""
import glob
import os
import sys

import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ths_his

BASE = r"D:\Program Files (x86)\同花顺软件\同花顺\history"
K_IDX = r"D:\TSP\data\kline_index_daily"
K_DAY = r"D:\TSP\data\kline_daily"


def truth(symbol):
    for root in (K_IDX, K_DAY):
        parts = []
        for f in sorted(glob.glob(os.path.join(root, 'date=*'))):
            try:
                df = pl.read_parquet(f)
            except Exception:
                continue
            if 'symbol' not in df.columns:
                continue
            s = df.filter(pl.col('symbol') == symbol)
            if s.height:
                parts.append(s.select(['date', 'open', 'high', 'low', 'close']))
        if parts:
            return pl.concat(parts, how='diagonal_relaxed').sort('date').to_dicts()
    return None


CASES = [
    ('shase/min/1A0001.min', '000001.SH'),
    ('shase/min/1A0002.min', '000002.SH'),
    ('shase/min/1B0680.min', '000680.SH'),
    ('shase/min/1B0688.min', '000688.SH'),
    ('sznse/min/399107.min', '399107.SZ'),
    ('stb/min/920526.min', '920526.BJ'),
    ('stb/min/920000.min', '920000.BJ'),
]

print('%-22s %-12s %10s %8s %9s %6s  %s' % ('file', 'symbol', 'scale', 'offset', 'max_err', 'days', 'window'))
all_ok = True
for rel, sym in CASES:
    p = os.path.join(BASE, rel.replace('/', os.sep))
    if not os.path.exists(p):
        print(rel, '缺失'); continue
    rows = truth(sym)
    if not rows:
        print('%-22s %-12s 无真值' % (rel, sym)); continue
    hd = ths_his.HdFile(p)
    sess = hd.sessions()
    n = len(sess)
    scale, offset = ths_his.constants_for(p)

    # 对齐搜索
    closes = [s[-1][4] for s in sess]
    best = None
    for oi in range(len(rows) - n + 1):
        win = rows[oi:oi + n]
        err = 0.0
        for s, tr in zip(sess, win):
            d = lambda x: (x + offset) * scale
            err = max(err,
                      abs(d(s[0][1]) - tr['open']),
                      abs(d(max(r[2] for r in s)) - tr['high']),
                      abs(d(min(r[3] for r in s)) - tr['low']),
                      abs(d(s[-1][4]) - tr['close']))
        if best is None or err < best[0]:
            best = (err, oi)
    err, oi = best
    win = rows[oi:oi + n]
    ok = err < 0.01
    all_ok &= ok
    print('%-22s %-12s %10.4f %8.2f %9.5f %6d  %s..%s %s' % (
        rel.split('/')[-1], sym, scale, offset, err, n,
        win[0]['date'], win[-1]['date'], 'OK' if ok else 'FAIL'))

print('\n结果:', 'ALL OK' if all_ok else 'FAILURES')
