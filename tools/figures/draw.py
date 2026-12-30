"""Self-contained SVG primitives. No network resources, JavaScript or external fonts."""
from html import escape

W = 1040
STYLE = """
svg{--bg:#f7f9fc;--panel:#ffffff;--ink:#132944;--sub:#485f77;--rule:#d7e0eb;
--p:#007866;--pfill:#e1f4f0;--d:#4153be;--dfill:#eaeefd;--hot:#ac510e;--warm:#fff1e1;
--pale:#c4d4e2;--faint:#edf2f7}
@media(prefers-color-scheme:dark){
svg{--bg:#101a2b;--panel:#17263b;--ink:#eff5ff;--sub:#b5c6dd;--rule:#36485f;
--p:#5fe2c6;--pfill:#103b3d;--d:#a5b4ff;--dfill:#27345a;--hot:#ffbc78;--warm:#483226;
--pale:#476484;--faint:#1d2d44}}
text{font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",
"Microsoft YaHei","Noto Sans CJK SC",Arial,sans-serif;font-variant-numeric:tabular-nums}
.mono{font-family:"SFMono-Regular",Consolas,"Liberation Mono",monospace}
"""


def color(c):
    if c.startswith(("#", "url(", "none")):
        return c
    return f"var(--{c})"


def num(x):
    return f"{x:.2f}".rstrip("0").rstrip(".")


class Canvas:
    def __init__(self, h, title, desc, background=True):
        self.h = h
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" '
            f'viewBox="0 0 {W} {h}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
            f'<style>{STYLE}</style>',
        ]
        if background:
            self.rect(1, 1, W-2, h-2, "bg", 18, "rule")

    def raw(self, xml):
        self.parts.append(xml)

    def rect(self, x, y, w, h, fill, r=0, line="none", width=1.5, opacity=1):
        self.raw(f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" '
                 f'rx="{r}" fill="{color(fill)}" stroke="{color(line)}" '
                 f'stroke-width="{width}" opacity="{opacity}"/>')

    def text(self, x, y, s, size=19, c="ink", bold=400, anchor="start", mono=False, spacing=0):
        cls = ' class="mono"' if mono else ""
        self.raw(f'<text{cls} x="{num(x)}" y="{num(y)}" font-size="{size}" '
                 f'font-weight="{bold}" text-anchor="{anchor}" fill="{color(c)}" '
                 f'letter-spacing="{spacing}">{escape(str(s))}</text>')

    def path(self, d, c="rule", width=2, fill="none", opacity=1, dash=""):
        attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.raw(f'<path d="{d}" fill="{color(fill)}" stroke="{color(c)}" '
                 f'stroke-width="{width}" opacity="{opacity}" stroke-linejoin="round" '
                 f'stroke-linecap="round"{attr}/>')

    def line(self, x, y, x2, y2, c="rule", width=1.5, **kw):
        self.path(f"M{num(x)} {num(y)}L{num(x2)} {num(y2)}", c, width, **kw)

    def dot(self, x, y, r, c, edge="none", width=1):
        self.raw(f'<circle cx="{num(x)}" cy="{num(y)}" r="{r}" fill="{color(c)}" '
                 f'stroke="{color(edge)}" stroke-width="{width}"/>')

    def arrow(self, x, y, direction, c, size=8):
        dx, dy = {"down": (0, 1), "up": (0, -1), "left": (-1, 0), "right": (1, 0)}[direction]
        a, b = x-dx*size, y-dy*size
        self.path(f"M{num(a+dy*size*.6)} {num(b-dx*size*.6)}L{x} {y}"
                  f"L{num(a-dy*size*.6)} {num(b+dx*size*.6)}Z", c, 1, c)

    def heading(self, title, unit):
        self.rect(34, 29, 6, 26, "p", 3)
        self.text(54, 51, title, 26, bold=700)
        self.text(1005, 50, unit, 18, "sub", 500, "end")

    def finish(self):
        return "\n".join([*self.parts, "</svg>", ""])
