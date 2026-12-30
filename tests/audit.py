"""CPU replay of pinned v0.30.0 branches and v11 draft loader (no live vLLM)."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile
import textwrap
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
HERE = Path(__file__).resolve().parent

sys.path.append(str(HERE.parent / "src"))
import audit_dspark as old
from ds41_engram_v11 import dspark_guard, load_probe, draft_audit, engram_pipeline

HASHES = {
    "a.tar.gz": "8540640c423fc8afe1dbd22fc3833ceb82efca31869d6f7ac61483ce968300c6",
    "v.tar.gz": "36888183808c62ea91c4118a807fca26938520b3dfc0f611f3910bef8627dae8",
    "config.json": "43d3b2bc55626893d59275b32e04068c0fc916f5c382eb91de73bdbade9c88f7",
}


def fragment(tar, name, first, last):
    source = tar.extractfile(name).read().decode().splitlines()
    return textwrap.dedent("\n".join(source[first-1:last]))


def source_check():
    for file, expected in HASHES.items():
        assert sha256((old.SOURCES/file).read_bytes()).hexdigest() == expected, file
    config = json.loads((old.SOURCES/"config.json").read_bytes())
    hf = NS(**config.get("text_config", config))
    assert hf.dspark_block_size == 5 and hf.dspark_target_layer_ids == [37, 38, 39]
    with tarfile.open(old.SOURCES/"v.tar.gz") as tar:
        name = "vllm-0.30.0/vllm/config/speculative.py"
        normalize = fragment(tar, name, 1436, 1438)
        check = fragment(tar, name, 1471, 1486)
    with tarfile.open(old.SOURCES/"a.tar.gz") as tar:
        root = "vllm-ascend-0.30.0/vllm_ascend/"
        width = fragment(tar, root+"spec_decode/dspark_proposer.py", 39, 47)
        loop = fragment(tar, root+"spec_decode/llm_base_proposer.py", 1574, 1599)
        model = tar.extractfile(root+"models/deepseek_v41/dspark.py").read().decode()
        assert model.count("self.block_size") == 1
    for k in (3, 4, 5, 6):
        obj = NS(num_speculative_tokens=k, draft_model_config=NS(hf_config=hf))
        env = dict(self=obj, draft_hf_config=hf, torch=torch, device="cpu")
        exec(normalize, env)
        assert hf.n_predict == 5
        try:
            exec(check, env)
        except ValueError:
            assert k == 6
            continue
        assert k != 6
        for anchor in (True, False):
            hf.sample_from_anchor = anchor
            for b in (1, 8):
                obj.max_batch_size = b
                exec(width, env)
                assert obj.num_query_per_req == k + int(not anchor)
                assert obj._dspark_draft_buffer.shape == (b,k+1)
                # Nonconstant simulated Markov bias tests inter-position dependencies.
                seed = torch.arange(b)
                obj._dspark_seed_buffer.copy_(seed)
                obj.model = NS(compute_draft_logits=lambda x: x, markov_embed=lambda ids: ids,
                               markov_bias=lambda ids: torch.nn.functional.one_hot((ids+1)%11, 11).float())
                env.update(lmhead_tp_enable=lambda: False, use_probabilistic=False,
                           dspark_has_vocab_mapping=False, sample_hidden_states=torch.zeros(b*k, 11))
                exec(loop, env)
                assert torch.equal(env["draft_token_ids"], (seed[:, None]+torch.arange(k+1))%11)
    print("PASS pinned V4.1 n_predict / K gate, V1 query width and greedy Markov loop")


def check_draft():
    fixture = old.fixture
    for k in (3, 4, 5):
        def configured(*args):
            w = fixture(*args)
            w.vllm_config.speculative_config.num_speculative_tokens = k
            return w
        print("K =", k, flush=True)
        with patch.multiple(old, HERE=HERE, fixture=configured, dspark_guard=dspark_guard,
                            draft_audit=draft_audit, engram_pipeline=engram_pipeline, load_probe=load_probe):
            old.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    source_check()
    check_draft()
