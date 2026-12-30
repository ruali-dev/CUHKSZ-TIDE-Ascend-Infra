"""Rebuild the three frozen platform profiles, or verify existing output."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import baseline
import check_config
from compact import compact
import stage

ROOT = baseline.ROOT
DIST = ROOT / "dist"


def assemble():
    profiles = {"v11-k4": compact(baseline.validate(), k=4)}
    for k in (4, 5):
        files = stage.release(k)
        check_config.check(files, k)
        profiles[f"v12-k{k}"] = files
    for name, data in profiles["v12-k5"].items():
        if name.endswith(".yaml"):
            data = stage.once(data, b"num_speculative_tokens: 5", b"num_speculative_tokens: 4")
        elif name in ("fast_executor.py", "experimental.py"):
            data = stage.once(data, b"_PACKAGE_K = 5", b"_PACKAGE_K = 4")
        if profiles["v12-k4"][name.replace("-k5.", "-k4.")] != data:
            raise ValueError("unexpected difference between widths: " + name)
    return profiles


def archive(files, path, namespace):
    with ZipFile(path, "w") as out:
        for name, data in [("", b""), *files.items()]:
            entry = ZipInfo(namespace + "/" + name)
            entry.create_system = 3
            entry.external_attr = (0o100644 << 16) if name else ((0o40755 << 16) | 0x10)
            out.writestr(entry, data, compress_type=ZIP_DEFLATED if name else 0)


def digest(data):
    return sha256(data).hexdigest()


def build(verify=False, allow_recompressed=False):
    profiles = assemble()
    reference = json.loads((ROOT / "configs/reference.json").read_bytes())
    if set(reference) != set(profiles):
        raise ValueError("release set mismatch")
    for key, files in profiles.items():
        if {n: digest(b) for n, b in files.items()} != reference[key]["files"]:
            raise ValueError(f"{key} differs from the reviewed file manifest")
    lines = []
    for key, files in profiles.items():
        namespace = baseline.NAME if key == "v11-k4" else stage.NAME
        folder = DIST / key / namespace
        bundle = DIST / (key + ".zip")
        if folder.parent.exists() and any(p != folder for p in folder.parent.iterdir()):
            raise ValueError(f"unexpected sibling package: {key}")
        if folder.exists() and {p.name for p in folder.iterdir()} - set(files):
            raise ValueError(f"unexpected upload file: {key}")
        if not verify:
            folder.mkdir(parents=True, exist_ok=True)
            for name, raw in files.items():
                (folder / name).write_bytes(raw)
            archive(files, bundle, namespace)
        with ZipFile(bundle) as z:
            if z.testzip() or z.namelist() != [namespace + "/" + n for n in ["", *files]]:
                raise ValueError(f"archive layout or CRC mismatch: {key}")
            for name, raw in files.items():
                if raw != z.read(namespace + "/" + name) or raw != (folder / name).read_bytes():
                    raise ValueError(f"archive / flat-file mismatch: {key}/{name}")
        checksum = digest(bundle.read_bytes())
        if checksum != reference[key]["zip"]:
            if not allow_recompressed:
                raise ValueError(f"{key} members match but ZIP differs, check Python/zlib version")
            print("NOTICE: recompressed ZIP, verified against original member hashes only")
        print(f"PASS {key} · {len(files)} members · {checksum}")
        for path in [bundle, *(folder / n for n in sorted(files))]:
            lines.append(f"{digest(path.read_bytes())}  {path.relative_to(DIST).as_posix()}\n")
    expected = "".join(lines).encode("ascii")
    sums = DIST / "SHA256SUMS"
    if not verify:
        sums.write_bytes(expected)
    if sums.read_bytes() != expected:
        raise ValueError("output manifest mismatch")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true", help="only read, never update dist")
    cli.add_argument("--allow-recompressed", action="store_true",
                     help="accept other compressor output only when every member matches")
    args = cli.parse_args()
    build(args.verify, args.allow_recompressed)
