"""Figures drawn only from the anonymized evidence in this repository."""
import csv
import json
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean, median

from draw import Canvas, num

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "benchmark/data"


def table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def display(x, places=2):
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def diamond(s, x, y, c, r=7):
    s.path(f"M{num(x-r)} {y}l{r} -{r} {r} {r} -{r} {r}Z", "panel", 1.3, c)



def highlights():
    samples = [Decimal(r["decode_tps"]) for r in table(DATA / "regression.csv")
               if r["version"] == "R3" and r["prompt_tokens"] == "32768"
               and r["completion_tokens"] == "512" and r["ok"] == "True"]
    retrieval = json.loads((DATA / "context.json").read_bytes())["retrieval"]
    hits = [hit for r in retrieval for hit in r["retrieval_hits"]]
    longest = max(r["prompt_tokens"] for r in retrieval)
    pairs = affinity_pairs()
    first, repeat = [display(mean(v)) for v in zip(*pairs[2:])]
    assert len(samples) == 4 and len(hits) == 12 and all(hits)
    s = Canvas(157, "三项独立实测", "单流解码、最大检索输入和低负载下同副本 128K 平均首输出等待。")
    for axis in (328, 679):
        s.line(axis, 27, axis, 130)
    for x, title, value, caption, col in [
        (164, "单流持续解码", display(median(samples))+" tok/s", "32K 输入 · 4 次中位数", "p"),
        (503, "最大检索输入", f"{longest:,}", f"token · 四档命中 {sum(hits)}/{len(hits)}", "d"),
        (859, "128K 首输出延迟", f"{first} → {repeat} s", "同副本首次与重复均值", "p"),
    ]:
        s.text(x, 42, title, 22, "ink", 650, "middle")
        s.text(x, 96, value, 39, col, 700, "middle")
        s.text(x, 132, caption, 20, "sub", 500, "middle")
    return s.finish()


def decode():
    rows = table(DATA / "regression.csv")
    labels = [
        ("v9-B", "v9 · 非投机"), ("v9-C", "v9 · K5"), ("v10", "v10 · K5"),
        ("v11", "v11 · K4"), ("v11-1M", "v11 · K4"), ("diag1", "诊断 1 · K4"),
        ("diag2", "诊断 2 · K4"), ("R3", "R3 · K5"),
    ]
    s = Canvas(540, "单流持续解码", "同一输入长度每版四次，每次生成 512 token。行内显示实测样本和中位数。")
    s.heading("单流持续解码", "tok/s   ·   每档 4 次 × 512 token")
    for i, (_, label) in enumerate(labels):
        y = 152 + 41*i + (16 if i >= 4 else 0)
        if i == 7:
            s.rect(23, y-19, 994, 38, "pfill", 8)
        s.text(110, y+7, label, 18, "ink", 650 if i == 7 else 500)
        if i in (0, 4):
            s.text(33, y+7, "256K" if i == 0 else "1M", 19, "sub", 700, mono=True)
    s.line(30, 303, 1010, 303)
    s.text(34, 99, "配置上限  /  实验组", 18, "sub", 600)
    for left, k, c in [(258, 32, "p"), (657, 128, "d")]:
        s.text(left, 99, f"{k}K 输入", 22, c, 700)
        scale = lambda t: left + (float(t)-15)*6.1
        for tick in (20, 30, 40, 50, 60):
            x = scale(tick)
            s.line(x, 128, x, 470, "rule", 1.4, dash="3 5")
            s.text(x, 121, tick, 16, "sub", 500, "middle", True)
        for i, (version, _) in enumerate(labels):
            samples = [Decimal(r["decode_tps"]) for r in rows if r["version"] == version
                       and int(r["prompt_tokens"]) == k*1024 and r["completion_tokens"] == "512"
                       and r["ok"] == "True"]
            assert len(samples) == 4 and min(samples) >= 15 and max(samples) <= 60
            y = 152 + 41*i + (16 if i >= 4 else 0)
            m = median(samples)
            s.line(scale(min(samples)), y, scale(max(samples)), y, c, 2, opacity=.6)
            for j, v in enumerate(samples):
                s.dot(scale(v), y+(-10, -5, 5, 10)[j], 3.8, "panel", c, 1.7)
            diamond(s, scale(m), y, c)
            s.text(left+345, y+7, display(m), 20, c if i == 7 else "ink", 700, "end", True)
    s.dot(44, 505, 4.5, "panel", "sub", 2)
    s.text(59, 511, "单次请求", 17, "sub")
    diamond(s, 193, 505, "sub")
    s.text(209, 511, "中位数", 17, "sub")
    s.line(318, 505, 355, 505, "sub", 2)
    s.text(366, 511, "实测范围", 17, "sub")
    s.text(1004, 511, "同一刻度   ·   组间同时改变了多项配置", 17, "sub", 500, "end")
    return s.finish()


def paired(title, unit, subtitle, labels, pairs, keys, places, maximum, ticks, note):
    """Show matched observations or two summaries on a common zero-based scale."""
    s = Canvas(197+len(pairs)*53, title, subtitle+"。"+note)
    s.heading(title, unit)
    s.text(35, 88, subtitle, 18, "sub")
    for x, label, c in [(764, keys[0], "d"), (914, keys[1], "p")]:
        s.dot(x, 82, 6, c)
        s.text(x+14, 89, label, 18, c, 600)
    scale = lambda t: 230 + float(t)/maximum*645
    for v in ticks:
        x = scale(v)
        s.line(x, 133, x, s.h-66, "rule", 1.5)
        s.text(x, 123, v, 16, "sub", 500, "middle", True)
    for i, (label, pair) in enumerate(zip(labels, pairs, strict=True)):
        y = 158+i*53
        s.text(36, y+7, label, 20, "ink", 600)
        a, b = pair
        assert 0 <= b < a <= maximum and scale(a)-scale(b) >= 68
        s.line(scale(b), y, scale(a), y, "pale", 5)
        for v, c, dx, anchor in [(a, "d", 15, "start"), (b, "p", -15, "end")]:
            s.dot(scale(v), y, 8, c, "panel", 2)
            s.text(scale(v)+dx, y+7, display(v, places), 19, c, 700, anchor, True)
    s.text(35, s.h-23, note, 17, "sub")
    return s.finish()


def cold():
    rows = table(ROOT / "evidence/first-step.csv")
    def sample(node, version):
        ranks = [r for r in rows if r["node"] == node and r["release"] == version]
        assert len(ranks) == 8 and all(int(r["events"]) == (2 if version == "v3" else 0) for r in ranks)
        return median(int(r["cpu_call_us"]) for r in ranks)/1e6

    pairs = [[sample(node, v) for v in ("v3", "v4")] for node in ("P0", "P1")]
    return paired("Triton 冷编译与首步耗时", "Worker CPU 调用  ·  秒",
                  "每个 P 副本首次短问，取 8 个 TP 的中位数", ["P0", "P1"], pairs,
                  ("v3", "v4"), 3, 10, range(0, 11, 2),
                  "v4 启用 C2 补热。首步新增编译从每 TP 两次降至零，图中未计入客户端和网络等待。")


def loading():
    rows = table(ROOT / "evidence/loader.csv")
    pairs = []
    for v in ("v5", "v6"):
        ranks = [r for r in rows if r["release"] == v]
        assert len(ranks) == 32
        loads = [int(r["wall_ms"]) for r in ranks]
        tables = [int(r["eng1_ms"])+int(r["eng14_ms"]) for r in ranks]
        pairs.append([median(loads)/1000, max(loads)/1000, median(tables)/1000])
    return paired("Engram 加载流水线", "32 个 Worker  ·  秒",
                  "普通片与两张表的读取在 v6 中重叠执行", ["加载中位数", "最慢 Worker", "两表前台中位数"],
                  list(zip(*pairs)), ("v5", "v6"), 2, 550, range(0, 501, 100),
                  "前两行统计 load_model。第三行先将每个 rank 的两表前台时间相加，再取中位数。各行不可累加。")


def affinity_pairs():
    rows = table(DATA / "affinity.csv")
    pairs = []
    for k in (32, 128):
        for node in ("P0", "P1"):
            selected = sorted((r for r in rows if r["prefill"] == node and int(r["prompt_tokens"]) == k*1024),
                              key=lambda r: int(r["sequence"]))
            assert len(selected) == 2 and selected[0]["session"] == selected[1]["session"]
            pairs.append([Decimal(r["ttft_ms"])/1000 for r in selected])
    return pairs


def prefix():
    pairs = affinity_pairs()
    labels = [f"{k}K   /   {node}" for k in (32, 128) for node in ("P0", "P1")]
    return paired("同副本前缀复用", "客户端 TTFT  ·  秒", "v10 低负载串行请求，逐对比较",
                  labels, pairs, ("首次", "重复"), 2, 36, range(0, 36, 5),
                  "每行是同一会话的两次请求。128K 两对的平均 TTFT 为 "
                  + " → ".join(display(mean(v)) for v in zip(*pairs[2:])) + " 秒。未做亲和开关消融。")


def context():
    rows = json.loads((DATA / "context.json").read_bytes())["retrieval"]
    assert len(rows) == 4
    s = Canvas(356, "长上下文检索", "每条输入对应三处目标位置。右侧独立显示客户端首输出延迟。")
    s.heading("长上下文检索", "v11 K4   ·   1M 上限")
    s.text(35, 103, "输入 token", 18, "sub", 600)
    s.text(210, 103, "目标位置  /  全部输入", 18, "sub", 600)
    s.text(723, 103, "TTFT（秒）", 18, "sub", 600)
    s.line(692, 81, 692, 293)
    for i, r in enumerate(rows):
        y = 144+i*45
        n = r["prompt_tokens"]
        assert 0 < n <= 1048576 and r["ttft_ms"] <= 500000
        s.text(35, y+7, f"{n:,}", 21, "ink", 600, mono=True)
        s.rect(210, y-8, 440, 16, "faint", 4)
        s.rect(210, y-8, 440*n/1048576, 16, "pfill", 4, "p", 1)
        assert len(r["needle_token_offsets"]) == 3 and r["retrieval_hits"] == [True]*3
        for offset in r["needle_token_offsets"]:
            s.dot(210+440*offset/1048576, y, 6, "p", "panel", 1)
        s.rect(723, y-8, 180, 16, "dfill", 4)
        s.rect(723, y-8, 180*r["ttft_ms"]/500000, 16, "d", 4)
        s.text(1004, y+7, display(r["ttft_ms"]/1000, 3), 19, "d", 600, "end", True)
    s.text(35, 330, "每档 1 次，圆点为实际命中的目标。输入条满宽为 1,048,576 token，延迟条满宽为 500 秒。", 17, "sub")
    return s.finish()


def agent():
    rows = table(DATA / "agent.csv")
    samples = json.loads((DATA / "agent-samples.json").read_bytes())
    # Sweep half-open request intervals, aggregating ties at the recorded 10 ms precision.
    changes = Counter()
    for row in rows:
        changes[int(row["start_ms"])] += 1
        changes[int(row["end_ms"])] -= 1
    start, end = min(changes), max(changes)
    x = lambda t: 89 + (t-start)/(end-start)*906
    y = lambda n: 244 - n*18
    n = peak = 0
    path = f"M89 {y(0)}"
    for t, delta in sorted(changes.items()):
        n += delta
        assert n >= 0
        peak = max(n, peak)
        path += f"H{num(x(t))}V{y(n)}"
    assert len(rows) == 505 and peak == 8 and n == 0
    s = Canvas(554, "Coding Agent 请求并发", "按请求起止时间重建在途数量，下方放大七路都有新输出的 25 秒。")
    s.heading("Coding Agent 请求并发", f"{len(rows)} 条入队   /   在途峰值 {peak}")
    left, right = samples["window_ms"]
    focus, until = samples["overlap_ms"]
    s.rect(x(left), 86, x(right)-x(left), 158, "warm", 3)
    s.text((x(left)+x(right))/2, 80, "繁忙半小时", 16, "hot", 600, "middle")
    for j in range(0, 9, 2):
        s.line(89, y(j), 995, y(j))
        s.text(70, y(j)+6, j, 17, "sub", 500, "end", True)
    for minute in range(0, 181, 30):
        t = start+minute*60000
        s.text(x(t), 272, f"{minute}", 17, "sub", 500, "middle", True)
    s.path(path+"Z", "none", 0, "p", .15)
    s.path(path, "p", 1.55)
    s.line(x(focus), 92, x(focus), 244, "hot", 2.5)
    s.dot(x(focus), 244, 5, "hot")
    s.text(35, 271, "分", 16, "sub")
    s.text(35, 319, "七路新输出采样", 21, "ink", 700)
    s.text(1003, 319, f"自第 {focus/60000:.1f} 分钟起   ·   每格 5 秒", 17, "sub", 500, "end")
    streams = samples["output_offsets_s"]
    assert len(streams) == 7 and until-focus == 25000 and samples["bucket_seconds"] == 5
    for j in range(5):
        s.rect(127+j*173, 337, 171, 162, "dfill" if j%2 == 0 else "faint", 5)
        s.text(127+j*173+86, 525, f"{j*5}–{(j+1)*5} s", 17, "sub", 500, "middle", True)
    for j, (key, offsets) in enumerate(streams.items()):
        assert {int(t//5) for t in offsets} == set(range(5))
        row = rows[int(key)-1]
        assert row["ordinal"] == key and row["outcome"] == "ok"
        assert int(row["start_ms"]) <= focus and int(row["end_ms"]) >= until
        cy = 351+j*22
        s.text(104, cy+5, "#"+key, 16, "sub", 500, "end", True)
        for t in offsets:
            s.dot(127+t*173/5, cy, 4.3, "d")
    return s.finish()


def timeline():
    import re
    doc = (ROOT / "docs/evolution.md").read_text("utf8")
    records = re.findall(r"^\| 12-(29|30) \| (\d\d:\d\d:\d\d) \| (v[\w-]+) \|", doc, re.M)
    expected = [f"v{i}" for i in range(2, 12)] + ["v11-diag", "v11-diag2", "v12-alpha-k5"]
    assert [r[2] for r in records] == expected
    s = Canvas(495, "工程演进时间线", "两天使用相同的小时刻度。圆点为服务配置创建，菱形为部署事件。")
    s.heading("第一阶段工程演进", "2026 年 12 月   ·   北京时间")
    def pos(clock):
        h, m, sec = map(int, clock.split(":"))
        return 65 + (h-10+m/60+sec/3600)*70

    for day, y, c in [(29, 156, "p"), (30, 360, "d")]:
        s.text(35, y-66, f"12 / {day}", 21, c, 700, mono=True)
        s.line(65, y, 975, y, "pale", 3)
        for hr in range(10, 24):
            x = 65+(hr-10)*70
            s.line(x, y-5, x, y+5, "sub", 1.5)
            s.text(x, y+89, f"{hr}:00", 16, "sub", 500, "middle", True)
    s.line(34, 266, 1006, 266)

    def label(x, y, to, up, msg, c, event=False):
        sign = -1 if up else 1
        s.path(f"M{num(x)} {y}v{sign*11}L{num(to)} {y+sign*30}", c, 1.6)
        if event:
            diamond(s, x, y, c, 8)
        else:
            s.dot(x, y, 6, c, "panel", 1.5)
        s.text(to, y+(-39 if up else 51), msg, 18, c, 650, "middle")

    # Label offsets keep adjacent versions readable. Nodes use the exact clock.
    names = ["v2 · Worker", "v3 · 追踪", "v4 · C2", "v5 · EP", "v6 · 读表", "v7 · 并行",
             "v8 · 预读", "v9 · K5", "v10 · 亲和", "v11 · K4", "diag 1", "diag 2", "v12 · K5"]
    anchors = [291, 402, 460, 519, 581, 636, 711, 869, 950, 98, 195, 282, 435]
    for i, (day, clock, _) in enumerate(records):
        early = day == "29"
        label(pos(clock), 156 if early else 360, anchors[i], i%2 == 0, names[i], "p" if early else "d")
    for clock in ("10:22:44", "17:06:37", "17:47:46", "20:48:14"):
        assert clock in doc
    label(pos("10:22:44"), 156, 124, False, "原生 PD 启动", "ink", True)
    label(pos("17:06:37"), 360, 553, False, "R3 就绪", "ink", True)
    a, b = pos("17:47:46"), pos("20:48:14")
    s.rect(a, 353, b-a, 14, "p", 7)
    s.text((a+b)/2, 322, "Coding Agent 实战", 19, "p", 650, "middle")
    s.text((a+b)/2, 407, "17:47 – 20:48", 17, "sub", 500, "middle", True)
    s.dot(43, 472, 6, "p")
    s.text(60, 478, "服务配置创建", 17, "sub")
    diamond(s, 247, 472, "ink")
    s.text(265, 478, "部署事件", 17, "sub")
    s.text(1005, 478, "两天使用相同的小时刻度，省略夜间时段", 17, "sub", 400, "end")
    return s.finish()
