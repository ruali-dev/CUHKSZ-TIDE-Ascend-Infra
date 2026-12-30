"""Package the verified deployment ZIPs and their redistribution notices."""
import argparse
from io import BytesIO
import json
from zipfile import ZipFile, ZipInfo

import build

OUTPUT = "CUHKSZ-TIDE-Ascend-Infra-phase1.zip"
PROFILES = ("v11-k4", "v12-k4", "v12-k5")
NOTICES = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "licenses/Apache-2.0.txt")


def render():
    build.build(verify=True)
    reference = json.loads((build.ROOT / "configs/reference.json").read_bytes())
    files = {}
    for key in PROFILES:
        name = key + ".zip"
        data = (build.DIST / name).read_bytes()
        if build.digest(data) != reference[key]["zip"]:
            raise ValueError(f"deployment ZIP changed during packaging: {name}")
        files[name] = data
    for name in NOTICES:
        data = (build.ROOT / name).read_bytes()
        if not data.strip():
            raise ValueError(f"empty notice: {name}")
        files[name] = data

    # The dist manifest also lists unpacked files absent from this archive.
    files["SHA256SUMS"] = "".join(
        f"{build.digest(data)}  {name}\n" for name, data in files.items()
    ).encode("ascii")
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            # ZipInfo defaults to a fixed timestamp and uncompressed storage.
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)
    return buffer.getvalue()


def bundle(verify=False):
    path = build.DIST / OUTPUT
    expected = render()
    if not verify:
        path.write_bytes(expected)
    if path.read_bytes() != expected:
        raise ValueError(f"distribution bundle mismatch: {path.name}")
    print(f"PASS {path.name} · {build.digest(expected)}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true", help="check existing output without writing")
    bundle(cli.parse_args().verify)
