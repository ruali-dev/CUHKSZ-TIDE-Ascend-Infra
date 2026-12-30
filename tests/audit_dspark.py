"""Replay the native v0.30.0 draft dispatch through the loader for all EP ranks.

Real checkpoint index, pinned EP filter/iterator and DSpark dispatch. Symbols
stand in for tensors, so this cannot establish numerical equivalence on NPU.
"""
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace as NS
from unittest.mock import patch
from uuid import uuid4
import shutil
import time

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "src"))
import replay_draft as replay
from fixtures import fixture
from ds41_engram_v11 import load_probe, draft_audit, dspark_guard, engram_pipeline

DEFAULT = replay.V + "model_executor/model_loader/default_loader.py"
SOURCES = Path(os.environ["DS41_SOURCES"])
INDEX = Path(os.environ["DS41_INDEX"])


@contextmanager
def sources(directory, env):
    tmp = HERE / (".replay-" + uuid4().hex)
    tmp.mkdir()
    try:
        modules = {}
        with tarfile.open(directory / "v.tar.gz") as v, tarfile.open(directory / "a.tar.gz") as a:
            for path, tar in ((DEFAULT, v), (replay.IO, v), (replay.DRAFT, a)):
                name = path.split("/", 1)[1][:-3].replace("/", ".")
                dest = tmp / name
                dest.write_bytes(tar.extractfile(path).read())
                modules[name] = NS(__name__=name, __file__=str(dest))
            replay.PINS[DEFAULT] = load_probe.PINS["vllm.model_executor.model_loader.default_loader"]
            env.update(instrument=lambda **kw: lambda f: f, time=time)
            replay.functions(v, DEFAULT, ["_init_ep_weight_filter", "load_weights"], env,
                             "DefaultModelLoader")
        dspark = modules["vllm_ascend.models.deepseek_v41.dspark"]
        modules["vllm_ascend.models.deepseek_v41"] = NS(dspark=dspark)
        with patch.dict(sys.modules, modules):
            yield dspark
    finally:
        shutil.rmtree(tmp)


def checked_writes(env, text, keys, rank, rotation, module, fault=None):
    worker = fixture(rank, "kv_producer" if rank % 2 == 0 else "kv_consumer", text)
    cfg = worker.vllm_config
    head = cfg.speculative_config.draft_model_config
    assert dspark_guard.profile(cfg) == "dspark"
    original_class = env["draft"]
    utils = NS(safe_open=object(), safetensors_weights_iterator=lambda: None,
               _prefetch_all_checkpoints=lambda *a, **kw: None)

    class Base:
        def load_model(self, vllm_config, model_config, prefix=""):
            self.load_weights(self.model, model_config)
            return self.model

    class Loader(Base):
        _init_ep_weight_filter = env["_init_ep_weight_filter"]
        load_weights = env["load_weights"]
        enable_weights_track = local_expert_ids = None
        counter_before_loading_weights = 0

        def __init__(self, obj, config, stream):
            self.model, self.load_config, self.stream = obj, config, stream

        def get_all_weights(self, model_config, model):
            return self.stream

    default = NS(DefaultModelLoader=Loader)
    modules = {"vllm.config": NS(get_current_vllm_config=lambda: cfg),
               "vllm.distributed": NS(get_dp_group=lambda: NS(rank_in_group=rank//8),
                                      get_pcp_group=lambda: None,
                                      get_tensor_model_parallel_rank=lambda: rank % 8)}
    env_ids = {}
    if fault == "ids":
        modules["vllm.distributed"].get_tensor_model_parallel_rank = lambda: (rank+1) % 8
    elif fault == "draft_ids":
        native_ids = env["compute_local_expert_ids"]
        def ids(n, *a, **kw):
            return native_ids(384, *a, **kw)
        env_ids = {"compute_local_expert_ids": ids}
    orig = Loader.load_weights, Loader.get_all_weights, utils.safe_open, utils._prefetch_all_checkpoints

    class Draft(original_class):
        def get_submodule(self, path):
            assert path in {f"model.layers.{i}.mlp.experts.routed_experts" for i in range(40, 43)}
            rows = [i - rank*8 if i//8 == rank else -1 for i in range(128)]
            if fault == "map":
                rows[rank*8], rows[rank*8+1] = 1, 0
            return NS(expert_map_manager=NS(expert_map=NS(tolist=lambda: rows)))

        def load_weights(self, weights):
            # Model parameters must be stable across calls, as in torch.nn.Module.
            params = dict(self.named_parameters())
            self.named_parameters = params.items
            callbacks = {k: v.weight_loader for k, v in params.items()}
            if fault == "rejected":
                p = params["model.layers.40.mlp.experts.routed_experts.w13_weight"]
                p.weight_loader = lambda *args, **kw: False
                callbacks["model.layers.40.mlp.experts.routed_experts.w13_weight"] = p.weight_loader
            self.load_weights = lambda stream: self.accept(super(Draft, self).load_weights(stream))
            run = engram_pipeline.Pipeline(worker, "auto", True)
            # The main model is covered by audit_cpu. Use a minimal target here.
            model = NS(load_weights=lambda stream: list(stream))
            target = Loader(model, cfg.load_config, iter(()))
            draft = Loader(self, cfg.speculative_config.draft_load_config, weights)
            try:
                with patch.dict(sys.modules, modules), patch.dict(env, env_ids), \
                        patch.object(load_probe, "approved_ids",
                        return_value=set(range(rank*24, rank*24+24))), patch.object(engram_pipeline,
                        "tables_for", side_effect=load_probe.Incompatible("no_device")), \
                        engram_pipeline.pipeline_scope(run, default, utils), \
                        draft_audit.audit_scope(run, default) as stats:
                    target.load_model(vllm_config=cfg, model_config=worker.model_config)
                    assert run.mode == "aux" and run.scope_loader is None
                    draft.load_model(vllm_config=cfg, model_config=head)
                assert stats["draft_ep"] == rank and stats["draft_writes"] == 72
                assert stats["draft_other"] == 76 and stats["draft_strategy"] == "lazy"
                assert run.kept == run.aux == 0 and stats["target_ms"] >= 0 and stats["draft_ms"] >= 0
                return self.result
            finally:
                assert "load_model" not in vars(Loader)
                assert orig == (Loader.load_weights, Loader.get_all_weights, utils.safe_open,
                                utils._prefetch_all_checkpoints)
                assert all(params[k].weight_loader is cb for k, cb in callbacks.items())

        def accept(self, result):
            self.result = result
            return result

    module.DSparkDeepseekV41ForCausalLM = Draft
    with patch.dict(env, draft=Draft), patch.object(dspark_guard, "ROOT", INDEX.parent):
        # The source check reads the actual local 1214 index.
        worker.model_config.model = head.model = str(INDEX.parent)
        return replay.writes(env, text, keys, rank, rotation)


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    data = INDEX.read_bytes()
    assert sha256(data).hexdigest() == load_probe.INDEX_SHA
    files = defaultdict(list)
    for key, shard in json.loads(data)["weight_map"].items():
        files[shard].append(key)
    for values in files.values():
        values.sort()
    assert tuple(sorted(files)) == load_probe.FILES
    env = replay.load_source(SOURCES)
    raw = json.loads((SOURCES / "config.json").read_bytes())
    with sources(SOURCES, env) as module:
        for rank in range(16):
            text = replay.normalized(env, raw, nested=bool(rank % 2))
            local = env["compute_local_expert_ids"](128, 16, rank)
            keys = replay.iterate(env, files, local, "lazy")
            assert len(keys) == 140876
            for rotation in (False, True):
                expected = replay.writes(env, text, keys, rank, rotation)
                actual = checked_writes(env, text, keys, rank, rotation, module)
                assert actual == expected and len(actual[0]) == (143 if rotation else 145)
        for fault, message in (("ids", "target EP IDs"), ("draft_ids", "draft EP IDs"),
                               ("map", "draft expert map"), ("rejected", "write rejected"),
                               ("missing", "incomplete expert"), ("alias", "non-routed")):
            remove = {"missing": "mtp.2.ffn.experts.127.w3.weight", "alias": "head.weight"}.get(fault)
            try:
                checked_writes(env, text, [k for k in keys if k != remove], rank, False, module, fault)
            except RuntimeError as err:
                assert message in str(err), str(err)
            else:
                raise AssertionError(fault)
    print("PASS: 16 EP ranks x 2 rotation branches, 72 successful routed callbacks per rank; "
          "native symbolic writes/order unchanged. Six faults rejected and hooks restored.")


if __name__ == "__main__":
    main()
