"""把同花顺 history 二进制分钟线导出成带日期的时间序列。

用法:
  python -I scripts/ths_export.py --dir history/stb/min --out out.parquet
  python -I scripts/ths_export.py --file history/shase/min/1A0001.min --stdout

日期来源优先级:
  1) TSP 日线里该标的的交易日历（最可靠）
  2) 该目录内任一文件的交易日数，倒推出"末尾 N 个 TSP 交易日"

因为 .min 的时间轴只是连续分钟序号、不含日期，所以日期必须外部提供。
"""

import argparse
import glob
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ths_his

THS_HIST = r"D:\Program Files (x86)\同花顺软件\同花顺\history"
TSP_DAILY = r"D:\TSP\data\kline_daily"
TSP_IDX = r"D:\TSP\data\kline_index_daily"


def trading_calendar(nfiles_days=None):
    """从 TSP 日线分区目录读出全部交易日（升序）。"""
    dates = []
    for root in (TSP_IDX, TSP_DAILY):
        for f in sorted(glob.glob(os.path.join(root, 'date=*'))):
            d = os.path.basename(f)[5:]
            if d not in dates:
                dates.append(d)
    return sorted(dates)


def symbol_calendar(symbol):
    """取某标的在 TSP 日线里出现过的交易日（升序）。"""
    import polars as pl
    out = []
    for root in (TSP_IDX, TSP_DAILY):
        for f in sorted(glob.glob(os.path.join(root, 'date=*'))):
            try:
                df = pl.read_parquet(f)
            except Exception:
                continue
            if 'symbol' not in df.columns:
                continue
            s = df.filter(pl.col('symbol') == symbol)
            if s.height:
                out.append(os.path.basename(f)[5:])
    return sorted(set(out))


def symbol_ohlc(symbol):
    """取某标的在 TSP 日线里的完整 OHLC 序列（升序），用于 calibrate。"""
    import polars as pl
    parts = []
    for root in (TSP_IDX, TSP_DAILY):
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
    if not parts:
        return []
    return pl.concat(parts, how='diagonal_relaxed').sort('date').to_dicts()


def session_dates(nsessions, symbol=None):
    if symbol:
        cal = symbol_calendar(symbol)
        if len(cal) >= nsessions:
            return cal[-nsessions:], 'symbol:%s' % symbol
    cal = trading_calendar()
    if len(cal) < nsessions:
        raise SystemExit('TSP 交易日历不足: %d < %d' % (len(cal), nsessions))
    return cal[-nsessions:], 'market'


def bar_times(session_len):
    """返回一个交易日内的分钟时间标签（09:31..11:30, 13:01..15:00）。"""
    labels = []
    for i in range(session_len):
        if i < 120:
            m = 9 * 60 + 31 + i
        else:
            m = 13 * 60 + 1 + (i - 120)
        labels.append('%02d:%02d' % (m // 60, m % 60))
    return labels


def export_file(path, symbol=None, scale=None, offset=None):
    """导出单文件。

    给出 symbol 时，优先用 calibrate() 反解常数并取得精确对齐的日期窗口
    （文件覆盖区间不一定等于 TSP 末尾 N 天，固定取末尾会整体错位）。
    """
    import polars as pl
    src = 'constants'
    dates = None
    if symbol:
        rows = symbol_ohlc(symbol)
        if rows:
            try:
                scale, offset, err, dates = ths_his.calibrate(path, rows)
                src = 'calibrate:%s e=%.5f' % (symbol, err)
            except Exception as e:
                print('标定失败(%s)，回退到已知常数: %s' % (symbol, e), file=sys.stderr)
    b = ths_his.bars(path, scale=scale, offset=offset)
    ndays = 1 + max(x[0] for x in b) if b else 0
    if dates is None:
        dates, dsrc = session_dates(ndays, symbol)
        src = dsrc
    sess_len = 1 + max(x[1] for x in b) if b else 0
    labels = bar_times(sess_len)
    out = []
    for di, bi, o, h, l, c, v, a in b:
        out.append({'date': dates[di], 'time': labels[bi],
                    'open': o, 'high': h, 'low': l, 'close': c,
                    'volume': v, 'amount': a})
    return pl.DataFrame(out), src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--file')
    ap.add_argument('--dir')
    ap.add_argument('--symbol', help='标的代码，用于精确取交易日历，如 920526.BJ')
    ap.add_argument('--out')
    ap.add_argument('--stdout', action='store_true')
    a = ap.parse_args()

    if a.file:
        df, src = export_file(a.file, a.symbol)
        print('日期来源: %s  %d 行' % (src, df.height), file=sys.stderr)
        if a.stdout:
            print(df.head(20))
        if a.out:
            df.write_parquet(a.out)
            print('写入 %s' % a.out, file=sys.stderr)
        return

    if a.dir:
        import polars as pl
        files = sorted(glob.glob(os.path.join(a.dir, '*.min')))
        if not files:
            raise SystemExit('目录无 .min 文件: %s' % a.dir)
        frames = []
        for p in files:
            code = os.path.basename(p)[:-4]
            sym = a.symbol or (code + '.BJ' if code[0] in '48' or code.startswith('92') else None)
            try:
                df, _ = export_file(p, sym)
            except Exception as e:
                print('跳过 %s: %s' % (code, e), file=sys.stderr)
                continue
            df = df.with_columns(pl.lit(code).alias('code'))
            frames.append(df)
        if not frames:
            raise SystemExit('无可用文件')
        all_df = pl.concat(frames)
        print('合计 %d 文件 / %d 行' % (len(frames), all_df.height), file=sys.stderr)
        if a.out:
            all_df.write_parquet(a.out)
            print('写入 %s' % a.out, file=sys.stderr)
        else:
            print(all_df.head(20))


if __name__ == '__main__':
    main()
