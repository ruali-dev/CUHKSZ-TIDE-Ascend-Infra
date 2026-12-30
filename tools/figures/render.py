"""Generate the documentation figures or check the committed bytes (Python 3.10+)."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import charts
import system_art

OUT = Path(__file__).resolve().parents[2] / "docs/assets/figures"
PLOTS = {
    "cover": system_art.banner,
    "highlights": charts.highlights,
    "architecture": system_art.architecture,
    "decode": charts.decode,
    "cold": charts.cold,
    "loading": charts.loading,
    "prefix": charts.prefix,
    "context": charts.context,
    "agent": charts.agent,
    "timeline": charts.timeline,
}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="fail on missing or stale figures")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Requires Python assertions")
    if not args.check:
        OUT.mkdir(exist_ok=True, parents=True)
    for name, plot in PLOTS.items():
        data = plot().encode("utf8")
        ET.fromstring(data)
        path = OUT / (name + ".svg")
        if not args.check:
            path.write_bytes(data)
        if not path.exists() or path.read_bytes() != data:
            raise SystemExit(f"Missing or stale: {path.name}")
        print(f"PASS {path.name}")
    if {p.stem for p in OUT.glob("*.svg")} != set(PLOTS):
        raise SystemExit("Unregistered SVG in figures directory")


if __name__ == "__main__":
    main()
