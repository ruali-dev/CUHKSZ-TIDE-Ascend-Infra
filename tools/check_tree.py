"""Check public text, document links, and release metadata without a network connection."""
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import unquote
from xml.etree import ElementTree as ET

import yaml

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIRS = {"src", "configs", "docs", "licenses", "tests", "tools", "build_tools", "evidence", "benchmark"}
SKIP = {".local", ".venv", "__pycache__", ".pytest_cache", "results"}
SENSITIVE = {
    "workstation path": r"(?i)(?<!\w)[a-z]:[\\/](?:users|dev|projects|workspace|downloads)[\\/]|/(?:home|Users)/[\w.-]+/",
    "personal email": r"(?i)[a-z0-9_.+-]+@(?!example\.invalid\b)[a-z0-9.-]+\.[a-z]{2,}",
    "private endpoint": r"(?<![\w.])(?:10|127)\.\d{1,3}\.\d{1,3}\.\d{1,3}\b|\b(?:192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b",
    "token or key": r"(?i)(?:bearer\s+[a-z0-9_.=-]{16,}|sk-[a-z0-9_-]{18,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[a-z0-9]{24,}|AKIA[A-Z0-9]{16})",
    "private deployment": r"(?i)(?:https?://[^\s/]+\.edu\.cn|\.svc\.cluster\.local|[?&](?:token|api_key|signature)=[^&\s]{8,})",
}


APACHE = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
# Only these visually reviewed, metadata-free PNGs are part of the public tree.
SCREENSHOTS = {
    "docs/assets/agent/neon-beats.png": "e3a25f2bdc7de116097f347c3d38adc2c90436c7b703ac1c9c809b36507991c1",
    "docs/assets/agent/pathfinder.png": "72da890adf94d574859f209626b6573dab658400b15bb3e979fcd77fc12fa637",
    "docs/assets/agent/singularity.png": "44a70b8730f6c29da80fdfd16ec37914a3e3386a6dc563ec3027e383d6ab5c24",
    "docs/assets/agent/astra-abyss.png": "99ddc7596b409499966b06385d6a8505548f4e779d33c1d8eea9675986a0d828",
}


def check_provenance(errors):
    for name, digest in {"LICENSE": APACHE, "licenses/Apache-2.0.txt": APACHE, **SCREENSHOTS}.items():
        path = ROOT / name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            errors.append(f"{name}: missing or changed, review before distribution")
    notice = (ROOT / "NOTICE").read_text("utf8")
    details = (ROOT / "THIRD_PARTY_NOTICES.md").read_text("utf8")
    attribution = "Copyright contributors to the vLLM project"
    if "Copyright 2026 ruali" not in notice or attribution not in notice:
        errors.append("NOTICE: missing attribution")
    for name in ("src/port030/gate/kernel.py", "src/port030/swa/kernel.py", "benchmark/retrieval.py"):
        raw = (ROOT / name).read_bytes()
        if attribution.encode() not in raw or b"SPDX-License-Identifier: Apache-2.0" not in raw or name not in details:
            errors.append(f"{name}: missing license or attribution")
        if name.endswith("kernel.py") and sha256(raw).hexdigest() not in details:
            errors.append(f"{name}: kernel digest not in third-party notices")


def exact(path):
    if not path.is_relative_to(ROOT):
        return False
    parent = ROOT
    for part in path.relative_to(ROOT).parts:
        if part not in {p.name for p in parent.iterdir()}:
            return False
        parent /= part
    return True


def main():
    files = [p for p in ROOT.iterdir() if p.is_file() and not p.name.startswith(".env")]
    for name in sorted(PUBLIC_DIRS):
        files.extend(p for p in (ROOT / name).rglob("*")
                     if p.is_file() and not SKIP.intersection(p.relative_to(ROOT).parts))
    errors, links, scripts = [], 0, 0
    check_provenance(errors)
    for p in sorted(files):
        name = p.relative_to(ROOT)
        if name.as_posix() in SCREENSHOTS:
            continue
        if p.suffix == ".svg" and name.parent.as_posix() == "docs/assets/figures":
            tree = ET.parse(p)
            allowed = {"svg", "g", "defs", "linearGradient", "stop", "clipPath", "rect",
                       "path", "text", "circle", "title", "desc", "style"}
            for node in tree.iter():
                if (node.tag.split("}")[-1] not in allowed
                        or any(k.lower().startswith("on") or k.endswith("href") for k in node.attrib)):
                    errors.append(f"{name}: unexpected SVG element or attribute")
            if re.search(r"@import|url\((?!#)|<!DOCTYPE", p.read_text("utf8"), re.I):
                errors.append(f"{name}: external SVG dependency")
        elif p.suffix not in {".md", ".py", ".txt", ".yaml", ".csv", ".json", ".sha256"} and p.name not in {".gitignore", ".gitattributes", "LICENSE", "NOTICE"}:
            errors.append(f"{name}: unreviewed type")
            continue
        text = p.read_text("utf-8")
        if p.suffix == ".py":
            compile(text, str(name), "exec", dont_inherit=True)
            scripts += 1
        if p.suffix == ".json":
            json.loads(text)
        if p.suffix == ".yaml":
            yaml.safe_load(text)
        for label, rule in SENSITIVE.items():
            if re.search(rule, text):
                errors.append(f"{name}: {label}")
        if p.suffix == ".md":
            targets = re.findall(r"\[[^\]\n]*\]\(([^)\n]+)\)", text)
            targets.extend(re.findall(r'<(?:img|a)\s+[^>]*?(?:src|href)="([^"]+)"', text))
            for target in targets:
                if target.startswith(("https://", "http://")):
                    continue
                file, _, anchor = unquote(target).partition("#")
                dest = (p.parent / file).resolve() if file else p
                links += 1
                if not exact(dest):
                    errors.append(f"{name}: broken link {target}")
                elif anchor and dest.suffix == ".md":
                    headings = re.findall(r"^#+ (.+)$", dest.read_text("utf8"), re.M)
                    slugs = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                    if anchor not in slugs:
                        errors.append(f"{name}: unknown heading {target}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"PASS {len(files)} files including {len(SCREENSHOTS)} screenshots, {scripts} Python modules, {links} internal links")


if __name__ == "__main__":
    main()
