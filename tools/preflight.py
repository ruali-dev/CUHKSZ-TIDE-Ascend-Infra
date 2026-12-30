"""Print a TIDE form worksheet, optionally checking a local model directory. No network."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath

import yaml

ROOT = Path(__file__).resolve().parents[1]
INDEX = "quant_model_weights.safetensors.index.json"


def inspect_model(folder, full=False):
    manifest = (ROOT / "configs/model-files.sha256").read_text("ascii")
    entries = {}
    for line in manifest.splitlines():
        digest, size, name = line.split()
        if name in entries or PurePosixPath(name).is_absolute() or ".." in name or "\\" in name:
            raise ValueError("unexpected file in model manifest")
        entries[name] = (digest, int(size))
    shards = {n for n in entries if n.startswith("quant_model_weights-")}
    if len(shards) != 83 or sum(entries[n][1] for n in shards) != 528035355536:
        raise ValueError("incorrect weight layout")
    for name, (digest, size) in entries.items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError("missing file or size mismatch: " + name)
        if full or name not in shards:
            with path.open("rb") as f:
                if file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError("digest mismatch: " + name)
    weights = json.loads((folder / INDEX).read_bytes())["weight_map"]
    if len(weights) != 187076 or set(weights.values()) != shards:
        raise ValueError("unexpected index layout")


def worksheet(profile, site):
    if not site.is_absolute() or ".." in site.parts or site.name != "site-packages":
        raise ValueError("supply an absolute container site-packages directory")
    namespace = "ds41_engram_" + profile.split("-")[0]
    k = int(profile[-1])
    folder = ROOT / "dist" / profile / namespace
    expected = json.loads((ROOT / "configs/reference.json").read_bytes())[profile]["files"]
    if {p.name: sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()} != expected:
        raise ValueError("rebuild the complete profile before upload")
    template = yaml.safe_load((ROOT / "configs/platform.yaml").read_bytes())
    template["upload"] = sorted(expected)
    template["mount"] = str(site / namespace)
    for role in ("prefill", "decode"):
        name = f"{role}-k{k}.yaml"
        cfg = yaml.safe_load((folder / name).read_bytes())
        if cfg["speculative-config"]["num_speculative_tokens"] != k:
            raise ValueError("width mismatch")
        template[role]["config"] = str(site / namespace / name)
        template[role]["resolved_worker"] = cfg["worker-cls"]
    return template


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("profile", choices=("v12-k5", "v12-k4", "v11-k4"))
    cli.add_argument("--site", type=PurePosixPath, default=PurePosixPath("/opt/python/lib/python3.12/site-packages"))
    cli.add_argument("--weights", type=Path, help="check metadata and all file sizes")
    cli.add_argument("--full", action="store_true", help="also hash the 83 large shards")
    args = cli.parse_args()
    if args.full and not args.weights:
        cli.error("--full requires --weights")
    sheet = worksheet(args.profile, args.site)
    if args.weights:
        inspect_model(args.weights, args.full)
        sheet["model_check"] = "all digests" if args.full else "metadata digests and shard sizes"
    print(yaml.safe_dump(sheet, sort_keys=False, allow_unicode=True))


if __name__ == "__main__":
    main()
