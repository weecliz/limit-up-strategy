"""盘点同花顺历史数据可解码范围与对 TSP 的补充价值。"""
import glob
import os
import struct
import sys

import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ths_his

BASE = r"D:\Program Files (x86)\同花顺软件\同花顺\history"
NAME16 = r"D:\Program Files (x86)\同花顺软件\同花顺\stockname\stockname_16_0.txt"
NAME144 = r"D:\Program Files (x86)\同花顺软件\同花顺\stockname\stockname_144_0.txt"


def names(path):
    out = {}
    try:
        for line in open(path, 'rb').read().decode('gbk', 'replace').splitlines():
            if '=' in line and not line.startswith('['):
                k, v = line.split('=', 1)
                out[k.strip()] = v.split('|')[0].split('@')[0].strip()
    except FileNotFoundError:
        pass
    return out


nm_idx = names(NAME16)
nm_stk = names(NAME144)

print('=== 目录盘点 ===')
for sub, kind in [('shase', 'min'), ('sznse', 'min'), ('sznse', 'day'),
                  ('stb', 'min'), ('shase', 'extra')]:
    d = os.path.join(BASE, sub, kind)
    fs = glob.glob(os.path.join(d, '*'))
    if not fs:
        continue
    sz = sum(os.path.getsize(f) for f in fs)
    cal = ths_his.constants_for(os.path.join(d, 'x.min'))
    print('%-16s %5d 文件  %8.1f MB  常数 %s' % (
        sub + '/' + kind, len(fs), sz / 1e6,
        ('scale=%.4f offset=%.2f' % cal) if cal else '需标定'))

print('\n=== TSP 库覆盖 ===')
for name, root in [('daily', r"D:\TSP\data\kline_daily"),
                   ('minute', r"D:\TSP\data\kline_minute"),
                   ('index_daily', r"D:\TSP\data\kline_index_daily")]:
    parts = sorted(glob.glob(os.path.join(root, 'date=*')))
    last = parts[-1] if parts else None
    if not last:
        continue
    df = pl.read_parquet(os.path.join(last, 'part.parquet'), columns=['symbol'])
    syms = df['symbol'].unique().to_list()
    bj = [s for s in syms if s.endswith('.BJ')]
    print('%-12s 最新分区 %s  %5d 标的  BJ=%d' % (
        name, os.path.basename(last)[5:], len(syms), len(bj)))

print('\n=== 同花顺 stb/min 明细（北交所+新三板个股）===')
files = sorted(glob.glob(os.path.join(BASE, 'stb', 'min', '*.min')))
by_pref = {}
for f in files:
    code = os.path.basename(f)[:-4]
    by_pref.setdefault(code[:2], []).append(code)
print('总文件 %d' % len(files))
for pref in sorted(by_pref):
    cs = by_pref[pref]
    print('  %s*  %4d 个   例: %s' % (pref, len(cs), cs[0] + ' ' + nm_stk.get(cs[0], '?')))

print('\n=== 指数 min（shase + sznse）===')
n_ind = 0
for sub in ('shase', 'sznse'):
    fs = sorted(glob.glob(os.path.join(BASE, sub, 'min', '*.min')))
    n_ind += len(fs)
print('指数分钟文件合计 %d 个' % n_ind)

print('\n=== 数据时间跨度（抽样）===')
for p in [os.path.join(BASE, 'stb', 'min', '920526.min'),
          os.path.join(BASE, 'shase', 'min', '1A0001.min'),
          os.path.join(BASE, 'sznse', 'day', '300502.day')]:
    if not os.path.exists(p):
        continue
    hd = ths_his.HdFile(p)
    s = hd.sessions()
    print('  %-22s %3d 交易日  %4d 根/日  共 %d 条' % (
        os.path.basename(p), len(s), len(s[0]) if s else 0, hd.count))
