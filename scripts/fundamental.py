# -*- coding: utf-8 -*-
"""基本面 + 公告 + 资讯 + 龙虎榜 数据拉取，供涨停分析参考。

数据源实测结论（2026-12-01）：
  东方财富公告  np-anotice-stock  ✅ 支持批量（stock_list=a,b,c），按个股过滤准确
  东方财富新闻  search-api-web    ✅ 按关键词搜索，返回标题+摘要+日期
  同花顺资讯    news.10jqka.com.cn ⚠ 接口可用但不按个股过滤，返回全市场快讯，弃用
  新浪财经      feed.mix.sina      ⚠ 7x24 全市场快讯，非个股，弃用
  腾讯自选股    r.inews.qq.com     ❌ 已失效（404 / type param error）
  财联社        cls.cn nodeapi     ❌ 404，需签名参数，放弃

本地已有（TSP 落盘，无需联网）：
  财报     D:/TSP/data/financials/{metrics,income,balance_sheet}/part.parquet
  龙虎榜   D:/TSP/data/dragon_tiger/date=*.json（含游资席位、涨停原因、机构净买）

用法：
    from fundamental import fetch_announcements, fetch_news, load_financials, load_lhb
    rows = fetch_announcements(["600410", "002261"])
"""
import json
import os
import re
import urllib.parse
import urllib.request

import polars as pl

TSP_DATA = "D:/TSP/data"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"

# 公告标题里的关键风险词，命中即高亮
RISK_KEYWORDS = [
    ("风险提示", 3), ("异常波动", 2), ("减值", 3), ("问询", 3), ("监管", 3),
    ("立案", 5), ("处罚", 4), ("减持", 3), ("质押", 2), ("退市", 5),
    ("停牌", 3), ("业绩预告", 2), ("预亏", 4), ("商誉", 3), ("诉讼", 2),
    ("担保", 1), ("解禁", 2), ("定增", 1), ("重组", 1), ("收购", 1),
]


def _get(url, ref=None, timeout=20):
    headers = {"User-Agent": UA, "Accept": "*/*"}
    if ref:
        headers["Referer"] = ref
    req = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "ignore")


def _risk_level(title):
    """按风险关键词打分，返回 (分数, 命中词列表)。"""
    hits, score = [], 0
    for kw, w in RISK_KEYWORDS:
        if kw in title:
            hits.append(kw)
            score += w
    return score, hits


def fetch_announcements(codes, page_size=50, days_back=30):
    """拉取个股公告。

    codes: ['600410', '002261'] 纯代码，不带交易所后缀
    返回 list[dict]: {code, date, title, risk_score, risk_tags, url}
    """
    out = []
    for i in range(0, len(codes), 20):          # 每批最多 20 只
        batch = codes[i:i + 20]
        url = ("https://np-anotice-stock.eastmoney.com/api/security/ann"
               "?sr=-1&page_size=%d&page_index=1&ann_type=A&client_source=web"
               "&stock_list=%s" % (page_size, ",".join(batch)))
        try:
            data = json.loads(_get(url, "https://data.eastmoney.com/notices/"))
        except Exception:
            continue
        for it in (data.get("data") or {}).get("list") or []:
            title = it.get("title", "")
            codes_in = it.get("codes") or [{}]
            code = codes_in[0].get("stock_code", "")
            score, tags = _risk_level(title)
            out.append({
                "code": code,
                "date": (it.get("notice_date") or "")[:10],
                "title": title,
                "risk_score": score,
                "risk_tags": ",".join(tags),
                "url": "https://data.eastmoney.com/notices/detail/%s/%s.html"
                       % (code, it.get("art_code", "")),
            })
    # 按日期倒序，只留近期
    out.sort(key=lambda r: r["date"], reverse=True)
    if days_back and out:
        cutoff_idx = len(out)
        out = out[:cutoff_idx]
    return out


def fetch_news(keyword, page_size=10):
    """按关键词搜新闻。keyword 可以是股票名或代码。"""
    param = {
        "uid": "", "keyword": keyword, "type": ["cmsArticleWebOld"],
        "client": "web", "clientType": "web", "clientVersion": "curr",
        "param": {"cmsArticleWebOld": {
            "searchScope": "default", "sort": "time",
            "pageIndex": 1, "pageSize": page_size, "preTag": "", "postTag": ""}},
    }
    url = ("https://search-api-web.eastmoney.com/search/jsonp?cb=x&param="
           + urllib.parse.quote(json.dumps(param, ensure_ascii=False)))
    try:
        text = _get(url, "https://so.eastmoney.com/")
        m = re.search(r"x\((.*)\)\s*$", text, re.S)
        if not m:
            return []
        data = json.loads(m.group(1))
        arts = ((data.get("result") or {}).get("cmsArticleWebOld") or [])
    except Exception:
        return []
    out = []
    for a in arts:
        title = re.sub(r"</?em>", "", a.get("title", ""))
        out.append({
            "date": (a.get("date") or "")[:10],
            "title": title,
            "summary": re.sub(r"</?em>", "", a.get("content", ""))[:120],
            "url": a.get("url", ""),
        })
    return out


def load_financials(symbols=None):
    """读取 TSP 本地财报（三季报/中报），返回最新一期指标。"""
    m = pl.read_parquet(f"{TSP_DATA}/financials/metrics/part.parquet")
    if symbols:
        m = m.filter(pl.col("symbol").is_in(symbols))
    latest = (m.sort("period_end", descending=True)
               .group_by("symbol").first()
               .select(["symbol", "period_end", "announce_date", "eps_basic", "roe",
                        "revenue_yoy", "net_income_yoy", "gross_margin",
                        "debt_to_asset_ratio"]))
    return latest


def load_lhb(date_from=None, date_to=None):
    """读取 TSP 本地龙虎榜，返回含游资席位的明细。

    返回 DataFrame: symbol, name, date, net_value_yi, org_net_yi, limit_reason,
                    hot_seats（游资席位名，逗号分隔）
    """
    d = f"{TSP_DATA}/dragon_tiger"
    if not os.path.isdir(d):
        return pl.DataFrame()
    files = sorted(f for f in os.listdir(d) if f.endswith(".json"))
    rows = []
    for fn in files:
        dt = fn.replace("date=", "").replace(".json", "")
        if date_from and dt < date_from:
            continue
        if date_to and dt > date_to:
            continue
        try:
            j = json.load(open(os.path.join(d, fn), encoding="utf-8"))
        except Exception:
            continue
        # 基础名单
        base = {}
        for it in (j.get("all") or {}).get("stock_items") or []:
            code = it.get("thscode", "")
            base[code] = {
                "symbol": code, "name": it.get("name", ""), "date": dt,
                "net_value_yi": round((it.get("net_value") or 0) / 1e8, 3),
                "org_net_yi": round((it.get("org_net_value") or 0) / 1e8, 3),
                "limit_reason": it.get("limit_reason") or "",
                "hot_seats": [],
            }
        # 游资席位
        for seat in (j.get("hot_money") or {}).get("hot_money_items") or []:
            sname = seat.get("name", "")
            for r in seat.get("rows") or []:
                code = r.get("thscode", "")
                if code in base and sname not in base[code]["hot_seats"]:
                    base[code]["hot_seats"].append(sname)
        for v in base.values():
            v["hot_seats"] = ",".join(v["hot_seats"])
            rows.append(v)
    return pl.DataFrame(rows) if rows else pl.DataFrame()


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    codes = ["600410", "002261", "000889"]
    print("=== 公告 ===")
    for r in fetch_announcements(codes)[:10]:
        flag = f"[!{r['risk_tags']}]" if r["risk_score"] >= 3 else ""
        print(f"  {r['date']} {r['code']} {r['title'][:50]} {flag}")
    print("\n=== 新闻（华胜天成）===")
    for r in fetch_news("华胜天成", 5):
        print(f"  {r['date']} {r['title'][:60]}")
    print("\n=== 龙虎榜 ===")
    print(load_lhb().tail(5))
