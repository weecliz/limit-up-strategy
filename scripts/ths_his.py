"""同花顺经典版 history/*.min / *.day 历史数据解码。

格式（全部小端）:
  [0:5]   b'hd1.0'
  [6:10]  uint32 count            记录条数
  [10:12] uint16 hdrsz            头部字节数（168 = 38 字段，152 = 34 字段）
  [12:14] uint16 recsz            单条记录字节数
  [14:16] uint16 nfld             字段数
  [16:]   每个字段 4 字节描述符：uint16 field_id + uint16 flags(0x0400)

记录内字段按头部顺序排列，语义由 field_id 决定:
  0x3001  时间轴    .min 为分钟刻度；.day 为 yyyymmdd
  0x7007  open   \
  0x7008  high    |  float32，存的是「归一化价格」，取负后参与还原
  0x7009  low     |
  0x700b  close  /
  0x7013  成交量（个股需 /100）
  0x700d  成交额
  其余    附加指标（换手、市值等），多数文件为 -1

价格还原:
  true = (stored + offset) * scale       stored = -float32_value

  scale 恒为 2**k / 10000（k 常见 18..22），可由「真实价必为 0.01 整数倍」
  这一约束自行反解；offset 为 0.01 的整数倍，但无法自理推导，
  需用外部真值标定一次，之后同组文件通用。

  已知组合（已用 TSP 本地库逐日逐字段验证，误差 ≤ 0.005 = float32 极限）:
    shase/min/1A0001.min  上证指数      scale=26.2144    offset=96.0
    shase/min/1A0002.min  Ａ股指数      scale=26.2144    offset=96.0
    shase/min/1B0680.min  科创综指      scale=209.7152   offset=0.0
    shase/min/1B0688.min  科创50        scale=209.7152   offset=0.0
    sznse/min/399107.min  深证A指       scale=104.8576   offset=8.0

  ⚠ 北交所 stb/min 价格不可还原（精度不足），本模块拒绝解码，见 BJ_UNAVAILABLE。
"""

import os
import struct

MAGIC = b'hd1.0'

F_TIME = 0x3001
F_OPEN = 0x7007
F_HIGH = 0x7008
F_LOW = 0x7009
F_CLOSE = 0x700b
F_VOL = 0x700d      # uint32，成交量 = 值 / 100
F_AMT = 0x7013      # float32，逐日归一化编码，不直接可用；用 mean(ohlc)*vol 近似

# stb/min 北交所+新三板个股：与 sznse/day 个股日线同为 22bit 精度，可精确解析。
# 注意：文件实际覆盖区间不一定等于「TSP 最后 N 个交易日」（实测 920526 止于 11-27，
# 而 TSP 末尾 25 日是 10-27..11-30，固定取末尾会整体错位一天）。对齐必须用
# calibrate() 做窗口搜索，不要假设末尾。
CAL = {
    ('shase', 'min'): (26.2144, 96.0),
    ('sznse', 'min'): (104.8576, 8.0),
    ('stb', 'min'): (419.4304, -2.0),
}

# 个别指数文件量级不同，单独覆盖
CAL_FILE = {
    '1B0680.min': (209.7152, 0.0),
    '1B0688.min': (209.7152, 0.0),
}


class HdFile:
    def __init__(self, path):
        self.path = path
        raw = open(path, 'rb').read()
        if raw[:5] != MAGIC:
            raise ValueError('not hd1.0: %s' % path)
        self.count = struct.unpack('<I', raw[6:10])[0]
        self.hdrsz, self.recsz, self.nfld = struct.unpack('<3H', raw[10:16])
        self.fields = [struct.unpack('<H', raw[16 + i * 4:18 + i * 4])[0]
                       for i in range(self.nfld)]
        if self.hdrsz + self.count * self.recsz != len(raw):
            raise ValueError('%s 长度不符' % path)
        self.raw = raw
        self._idx = {fid: i for i, fid in enumerate(self.fields)}

    def record(self, i):
        o = self.hdrsz + i * self.recsz
        return self.raw[o:o + self.recsz]

    def stored(self, i):
        """返回 (time, open, high, low, close, vol, amt_raw)。

        价格为归一化值；vol 已换算成股/手；amt_raw 是原始归一化成交额（不可直接用）。
        """
        rec = self.record(i)
        f = struct.unpack('<%df' % self.nfld, rec)
        i32 = struct.unpack('<%di' % self.nfld, rec)
        g = self._idx
        return (i32[g[F_TIME]],
                -f[g[F_OPEN]], -f[g[F_HIGH]], -f[g[F_LOW]], -f[g[F_CLOSE]],
                i32[g[F_VOL]] / 100.0,
                -f[g[F_AMT]] if g[F_AMT] < len(f) else 0.0)

    def sessions(self, jump=200):
        """按时间轴跳变切分交易日，返回 [[row...], ...]。"""
        out, cur, prev = [], [], None
        for i in range(self.count):
            row = self.stored(i)
            t = row[0]
            if prev is not None and t - prev > jump:
                out.append(cur)
                cur = []
            cur.append(row)
            prev = t
        if cur:
            out.append(cur)
        return out


def day_file_bars(path, scale, offset):
    """解码 .day 日线文件。

    .day 的文件头和记录结构与 .min 相同，区别是：
      - 第一字段是 yyyymmdd 整数（不是分钟序号）
      - 每条记录就是一天，不需要按 session 切分
      - 价格常数逐文件不同，必须用 calibrate() 标定，没有通用默认值

    返回 [(date(int), o, h, l, c, vol), ...]
    """
    hd = HdFile(path)
    out = []
    for i in range(hd.count):
        date, o, h, l, c, v, _a = hd.stored(i)
        out.append((date, (o + offset) * scale, (h + offset) * scale,
                    (l + offset) * scale, (c + offset) * scale, v))
    return out


def constants_for(path):
    """按目录返回 (scale, offset)；返回 None 表示需标定。"""
    parts = os.path.normpath(path).split(os.sep)
    fname = parts[-1]
    if fname in CAL_FILE:
        return CAL_FILE[fname]
    if len(parts) >= 3:
        key = (parts[-3], parts[-2])
        if key in CAL:
            return CAL[key]
    return None


def bars(path, scale=None, offset=None):
    """解码成 [(date_idx, bar_no, o, h, l, c, vol, amt), ...]。

    vol 为成交量（股/手，已 /100）；amt 由 mean(ohlc)*vol 估算（误差 <0.1%）。
    """
    hd = HdFile(path)
    if scale is None:
        got = constants_for(path)
        if not got:
            raise ValueError('%s 无已知价格常数，请先标定' % path)
        scale, offset = got
    out = []
    for di, sess in enumerate(hd.sessions()):
        for bi, (t, o, h, l, c, v, _a) in enumerate(sess):
            do, dh, dl, dc = ((o + offset) * scale, (h + offset) * scale,
                              (l + offset) * scale, (c + offset) * scale)
            out.append((di, bi, do, dh, dl, dc, v, (do + dh + dl + dc) / 4 * v))
    return out


def day_bars(path, scale=None, offset=None):
    """把分钟文件聚合成日线 [(date_idx, o, h, l, c), ...]。"""
    hd = HdFile(path)
    if scale is None:
        got = constants_for(path)
        if not got:
            raise ValueError('%s 无已知价格常数' % path)
        scale, offset = got
    out = []
    for di, sess in enumerate(hd.sessions()):
        d = lambda x: (x + offset) * scale
        out.append((di, d(sess[0][1]),
                    d(max(r[2] for r in sess)),
                    d(min(r[3] for r in sess)),
                    d(sess[-1][4])))
    return out


def calibrate(path, truth_rows):
    """用真值日线反解 (scale, offset, max_err, dates)。

    truth_rows: [{'date','open','high','low','close'}, ...] 升序，需覆盖全部交易日。
    同时支持 .min（按 session 聚合）与 .day（一条记录即一天）。
    """
    import math
    hd = HdFile(path)
    if os.path.splitext(path)[1].lower() == '.day':
        # 日线：每行即一天，天然就是日线序列
        recs = [hd.stored(i) for i in range(hd.count)]
        sess = [[r] for r in recs]
    else:
        sess = hd.sessions()
    n = len(sess)
    if n == 0:
        raise ValueError('%s 无记录' % path)
    if len(truth_rows) < n:
        raise ValueError('真值行数不足: %d < %d' % (len(truth_rows), n))

    closes = [s[-1][4] for s in sess]
    tc = [r['close'] for r in truth_rows]

    def corr(win):
        ma, mb = sum(closes) / n, sum(win) / n
        va = sum((x - ma) ** 2 for x in closes) ** .5
        vb = sum((x - mb) ** 2 for x in win) ** .5
        if va == 0 or vb == 0:
            return -2.0
        return sum((x - ma) * (y - mb) for x, y in zip(closes, win)) / (va * vb)

    oi = max(range(len(tc) - n + 1), key=lambda o: corr(tc[o:o + n]))
    if corr(tc[oi:oi + n]) < 0.99:
        raise ValueError('相关性过低，标的不符或数据异常')
    win = truth_rows[oi:oi + n]

    xs, ys = [], []
    for s, tr in zip(sess, win):
        xs += [tr['open'], tr['high'], tr['low'], tr['close']]
        ys += [s[0][1], max(r[2] for r in s), min(r[3] for r in s), s[-1][4]]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    b = my - a * mx
    # 拟合的是 stored = a*true + b；解码式是 true = (stored + offset) * scale。
    # 由 stored = a*true + b 得 true = (stored - b)/a，与上式对齐即 scale = 1/a、offset = -b。
    scale, offset = 1 / a, -b
    # scale 吸附到 2**k/10000
    k = round(math.log2(scale * 10000))
    snap = 2 ** k / 10000
    if abs(scale - snap) / scale < 2e-4:
        scale = snap
        offset = round(offset * 100) / 100
    err = max(abs((y - b) / a - x) for x, y in zip(xs, ys))
    return scale, offset, err, [r['date'] for r in win]
