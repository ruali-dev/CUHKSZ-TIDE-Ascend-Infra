"""Run in a fresh interpreter to exclude the modular package from sys.modules."""
import argparse
from importlib import import_module
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "dist"
sys.path[:0] = [str(ROOT / "build_tools"), str(ROOT / "src")]
from baseline import NAME, validate
from compact import compact


def check(k, replay=False):
    folder = HERE / ("v11-k4" if NAME == "ds41_engram_v11" else f"compact-k{k}")
    expected = compact(validate(), k)
    assert {p.name for p in (folder / NAME).iterdir()} == set(expected)
    assert all((folder / NAME / n).read_bytes() == b for n,b in expected.items())
    sys.path.insert(0, str(folder))
    sys.path.remove(str(ROOT / "src"))
    payload = import_module(NAME + ".spawn_payload")
    assert "torch" not in sys.modules and "vllm" not in sys.modules
    assert pickle.loads(pickle.dumps(payload.PayloadProcess)) is payload.PayloadProcess
    assert import_module(NAME + ".affinity").PrefillAffinityMiddleware
    with patch.dict(sys.modules, {"vllm.v1.executor": NS(multiproc_executor=NS(MultiprocExecutor=object))}):
        ex = import_module(NAME + ".fast_executor")
        assert ex.PayloadProcess is payload.PayloadProcess
        assert pickle.loads(pickle.dumps(ex.FastExecutor)) is ex.FastExecutor
    import torch
    class NPUWorker:
        def determine_available_memory(self):
            return 9000
        def initialize_from_config(self, kv_cache_config):
            return kv_cache_config
        def compile_or_warm_up_model(self):
            return 42
        def execute_model(self, output):
            return output
        def sample_tokens(self, output):
            return output
    sys.modules["vllm_ascend.worker.worker"] = NS(NPUWorker=NPUWorker)
    worker = import_module(NAME + ".load_worker")
    for module in (payload,ex,worker):
        assert Path(module.__file__).resolve().parent == (folder/NAME).resolve()
    assert pickle.loads(pickle.dumps(worker.LoadWorker)) is worker.LoadWorker
    assert worker.PINS is payload.PINS
    assert worker.SPARK_PINS is not worker.PIPELINE_PINS
    assert worker.profile is payload.profile
    sys.path.append(str(ROOT / "src"))
    from fixtures import fixture
    import scratch as prev
    # The scratch interpreter calls its probe pins PINS. The merged worker also
    # has the unrelated loader PINS table, so pass only the kernel API here.
    api = NS(PINS=worker.SPARK_PINS, reviewed=worker.reviewed, EXPAND=worker.EXPAND, SWA=worker.SWA)
    with patch.object(prev,"probe",api):
        env = prev.upstream()
    for width in (3,4,5):
        for role in ("kv_consumer","kv_producer"):
            w=worker.LoadWorker()
            vars(w).update(vars(fixture(0,role)))
            w.vllm_config.speculative_config.num_speculative_tokens=width
            w.model_runner=NS(use_async_scheduling=True)
            w._load_echo = None
            kv = NS(num_blocks=64, kv_cache_groups=[NS(kv_cache_spec=NS(
                block_size=128, page_size_bytes=128, model_version="deepseek_v41"))],
                kv_cache_tensors=[NS(size=8192, block_stride=128)])
            assert w.determine_available_memory()==9000 and w.initialize_from_config(kv) is kv
            assert payload.profile(w.vllm_config)=="dspark"
            knobs = NS(compilation=NS(listener=None))
            with patch.dict(sys.modules, {"triton": NS(knobs=knobs)}), \
                 patch.object(worker,"_check_layout"), \
                 patch.object(worker,"warmup_engram",return_value={}) as engram, \
                 patch.object(worker,"warmup_slot_mapping",return_value={"status":"ok"}), \
                 patch.object(worker,"warmup_extra",return_value={"status":"ok"}), \
                 patch.object(worker,"_warm_c2",return_value={"status":"ok"}), \
                 patch.object(worker,"warmup",return_value={"status":"ok","k":width}):
                assert w.compile_or_warm_up_model()==42
                engram.assert_called_once_with(w, warm_lookup=True)
                assert "kvphys=8192" in w._extra_echo and f"spark_k={width}" in w._extra_echo
                assert "kvphys=8192" in w._v4_trace.summary
                assert (w._rounds is not None)==(role=="kv_consumer")
                step=NS(total_num_scheduled_tokens=width+1,num_scheduled_tokens={"r":width+1},
                        scheduled_spec_decode_tokens={"r":[1]*width})
                assert w.execute_model(step) is step and w.sample_tokens(step) is step
                if w._v4_trace is not None:
                    w._v4_trace.close()
            for anchor in (True,False):
                result=worker.run_scratch("cpu",lambda:None,env[worker.EXPAND],
                       env["build_dspark_swa_indices_triton"],[(32,1),(128,2048)],
                       128799,anchor,role=="kv_consumer",width)
                assert result["k"]==width
    print("PASS: flat files, namespace, pickle, boot isolation, warmup and CPU scratch, round dispatch")
    if replay:
        import audit
        # Use the compiled namespace for the entire original symbolic EP replay.
        with patch.multiple(audit,dspark_guard=payload,load_probe=payload,
                            draft_audit=worker,engram_pipeline=worker):
            audit.check_draft()


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--k",type=int,default=4,choices=(4,))
    args.add_argument("--replay", action="store_true")
    opts=args.parse_args()
    check(opts.k,opts.replay)
