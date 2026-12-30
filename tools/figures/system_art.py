"""The cover is an illustration. The system diagram encodes deployed roles and paths."""
from math import sin

from draw import Canvas, num


def banner():
    s = Canvas(222, "CUHKSZ TIDE · Ascend Infra", "四机 32 卡 Ascend 910B 分布式推理", False)
    s.raw("""<defs>
<linearGradient id="sea" x2="1" y2="0.36">
<stop stop-color="#09162a"/><stop offset=".5" stop-color="#102744"/>
<stop offset="1" stop-color="#142149"/></linearGradient>
<linearGradient id="current"><stop stop-color="#23deba" stop-opacity="0"/>
<stop offset=".44" stop-color="#35decb"/><stop offset="1" stop-color="#919aff"/></linearGradient>
<clipPath id="edge"><rect width="1040" height="222" rx="18"/></clipPath>
</defs><g clip-path="url(#edge)">""")
    s.rect(0, 0, 1040, 222, "url(#sea)")
    for i in range(29):
        # Phase-shifted curves link the two groups of accelerator boards.
        y = 78 + 3.8*i
        s.path(f"M345 {num(y+55)} C520 {num(y+64)} 535 {num(y-100)} 687 {num(y-45)} "
               f"S880 {num(y+78)} 1080 {num(y-85)}", "url(#current)", 1.25,
               opacity=round(.16 + .12*sin(i*.36), 3))
    for x in range(522, 1040, 24):
        for y in range(14, 222, 24):
            s.dot(x, y, .9, "#385678")
    for i in range(5):
        y = 109 + i*5
        s.path(f"M570 {y+20} C695 {y+20} 687 {y-44} 776 {y-14} S915 {y+22} 1030 {y-36}",
               "url(#current)", 1.8, opacity=.85)
    for x, y, side in [(655, 63, 0), (892, 63, 1), (615, 143, 0), (852, 143, 1)]:
        edge, face, core = (("#4ce7c9", "#105158", "#8ef7dc"),
                            ("#97acff", "#333d7f", "#c5cfff"))[side]
        def plane(px, py):
            return f"{num(x+px-py)} {num(y+.44*(px+py))}"

        def tile(a, b, w, h, depth, ink, line, stroke):
            s.raw(f'<g transform="translate(0 {depth})">')
            s.path("M" + "L".join(plane(i, j) for i, j in
                                 [(a,b), (a+w,b), (a+w,b+h), (a,b+h)]) + "Z",
                   line, stroke, ink)
            s.raw('</g>')
        for z in (14, 8, 2):
            tile(-55, -32, 110, 64, z, "#102443", edge, 1)
        tile(-55, -32, 110, 64, 0, face, edge, 1.6)
        for col in range(4):
            for row in range(2):
                a, b = col*25-47, row*26-24
                tile(a, b, 19, 19, -2, "#10243d", edge, 1.2)
                tile(a+3, b+3, 13, 13, -4, edge, core, .8)
        for led in range(3):
            s.dot(x-58+led*6, y-2+led*2.64, 1.4, core)
    # A three-line wave also functions as the cover mark at thumbnail size.
    for y in (27, 35, 43):
        s.path(f"M44 {y} q9 -9 18 0 t18 0", "#5fe8cd", 3.5)
    s.text(99, 43, "CUHKSZ  /  TIDE", 21, "#bfdae9", 600, mono=True, spacing=2)
    s.text(40, 132, "Ascend Infra", 74, "#f6fbff", 700, spacing=-2)
    s.text(45, 181, "四机 32 卡", 24, "#6fedd7", 650)
    s.line(186, 161, 186, 184, "#64819c")
    s.text(211, 181, "Ascend 910B  ·  PD 分离推理", 23, "#e0ecff", 500)
    s.raw("</g>")
    return s.finish()


def architecture():
    s = Canvas(694, "四机 32 卡的 PD 分离架构",
               "Router 分派请求。P 侧选择副本，D 侧从 P 拉取 KV，经 Router 流式返回。两侧独立组建 EP16。")
    s.heading("请求路由与 KV 交接", "4 × 8 Ascend 910B")
    s.rect(34, 82, 240, 68, "panel", 12, "rule")
    s.text(154, 123, "Chat  /  Coding Agent", 20, bold=600, anchor="middle")
    s.rect(393, 82, 254, 68, "ink", 12)
    s.text(520, 124, "PD Router", 26, "bg", 700, "middle")
    s.line(274, 101, 390, 101, "sub", 2)
    s.arrow(391, 101, "right", "sub")
    s.line(390, 132, 276, 132, "sub", 2)
    s.arrow(276, 132, "left", "sub")
    s.text(332, 94, "请求", 16, "sub", 500, "middle")
    s.text(332, 122, "SSE", 16, "sub", 600, "middle", True)
    s.text(1004, 109, "每侧独立并行域", 19, "sub", 500, "end")
    s.text(1004, 139, "DP2 × TP8  /  EP16", 24, "ink", 700, "end", True)

    for x, col, tint, label, hook, names in [
        (34, "p", "pfill", "Prefill", "P 侧 API  ·  会话亲和与负载判断",
         [("P0", "API + 引擎"), ("P1", "headless")]),
        (634, "d", "dfill", "Decode", "D 侧 API  ·  目标验证与草稿生成",
         [("D0", "API + 引擎"), ("D1", "API + 引擎")]),
    ]:
        mid = x+186
        left = col == "p"
        start = 430 if left else 610
        end = mid-14 if left else mid+14
        back = mid+14 if left else mid-14
        out = 467 if left else 573
        sign = -1 if left else 1
        s.path(f"M{start} 150V163Q{start} 171 {start+sign*8} 171H{end-sign*8}"
               f"Q{end} 171 {end} 179V234", col, 2.5)
        s.arrow(end, 234, "down", col)
        s.path(f"M{back} 234V208Q{back} 200 {back-sign*8} 200H{out+sign*8}"
               f"Q{out} 200 {out} 192V152", col, 2, dash="5 5")
        s.arrow(out, 152, "up", col)
        s.text((end+start)/2, 163, "① 预填充" if left else "② 解码请求",
               17, col, 600, "middle")
        s.text((back+out)/2, 221, "KV 连接信息" if left else "SSE 输出", 17, col, 500, "middle")

        s.rect(x, 238, 372, 330, "panel", 15, "rule")
        s.rect(x+1, 239, 370, 85, tint, 14)
        s.text(x+21, 275, label, 28, col, 700)
        s.text(x+350, 273, "2 × 8 NPU", 19, col, 600, "end", True)
        s.text(x+21, 307, hook, 19, "ink", 500)
        for i, (name, api) in enumerate(names):
            y = 345 + i*54
            s.text(x+21, y+22, name, 22, col, 700, mono=True)
            s.text(x+65, y+21, api, 17, "sub", 500)
            for k in range(8):
                u = x+185+k*21
                s.rect(u, y, 16, 27, tint, 3, col, 1.3)
                s.rect(u+4, y+7, 8, 13, col, 1.5)
        s.line(x+21, 451, x+351, 451)
        s.text(x+21, 485, "LoadWorker" if left else "ExperimentalDWorker", 22, col, 600, mono=True)
        s.text(x+21, 517, "前缀复用  ·  分块 Prefill" if left else "DSpark 查询图  ·  旋转门控",
               19, "ink", 500)
        s.text(x+21, 545, "C2 与 Indexer 进程内预热" if left else "SWA 槽位映射融合", 18, "sub")
        s.line(mid, 568, mid, 601, "sub", 2)
        s.dot(mid, 569, 4, "sub")
    s.text(520, 350, "Mooncake", 23, "ink", 700, "middle")
    s.text(520, 380, "KV 数据", 18, "sub", 500, "middle")
    for y in (393, 400, 407):
        s.line(406, y, 619, y, "p", 2)
    s.arrow(633, 400, "right", "p", 16)
    s.text(520, 438, "D 从选中的 P 拉取", 18, "ink", 500, "middle")
    s.text(520, 465, "8 个 TP 并行", 17, "sub", 400, "middle")
    s.rect(34, 600, 972, 68, "faint", 12, "rule")
    s.text(57, 642, "两侧共享扩展", 21, "ink", 700)
    s.line(211, 616, 211, 652)
    s.text(237, 642, "自定义执行器     /     MoE 权重过滤     /     Engram 读表流水线     /     Triton 补热",
           19, "ink", 500)
    return s.finish()
