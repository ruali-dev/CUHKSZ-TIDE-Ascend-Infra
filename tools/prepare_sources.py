"""Prepare only the 0.30.0 Python sources used by the optional CPU harness."""
from hashlib import file_digest
import os
from pathlib import Path
import tarfile


ARCHIVES = {
    "v.tar.gz": ("36888183808c62ea91c4118a807fca26938520b3dfc0f611f3910bef8627dae8",
                 "vllm-0.30.0/vllm", ("v1/executor/multiproc_executor.py", "v1/metrics/prometheus.py")),
    "a.tar.gz": ("8540640c423fc8afe1dbd22fc3833ceb82efca31869d6f7ac61483ce968300c6",
                 "vllm-ascend-0.30.0/vllm_ascend", (
                     "attention/dsa_v41.py", "ascend_forward_context.py",
                     "models/deepseek_v41/dspark.py", "models/deepseek_v41/engram/common.py",
                     "spec_decode/dspark_proposer.py", "spec_decode/llm_base_proposer.py",
                     "ops/triton/spec_decode/utils.py", "ops/triton/spec_decode/dspark_swa_indices.py")),
}


def main():
    source = Path(os.environ.get("DS41_SOURCES", ".local/upstream"))
    dest = Path(__file__).resolve().parents[1] / ".local/source-030"
    for name, (digest, prefix, members) in ARCHIVES.items():
        archive = source / name
        with archive.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"{name} differs from the tested archive")
        with tarfile.open(archive) as tar:
            for member in members:
                raw = tar.extractfile(prefix + "/" + member).read()
                path = dest / prefix.split("/")[1] / member
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists() and path.read_bytes() != raw:
                    raise ValueError(f"local modification: {member}")
                if not path.exists():
                    path.write_bytes(raw)
        print(f"PASS {name}: {len(members)} reference files")


if __name__ == "__main__":
    main()
