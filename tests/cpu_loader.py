"""Offline rollout gates. Tested with Python 3.12, CPU Torch and PyYAML."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from zipfile import ZipFile

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from ds41_engram_v11 import indexer_probe, dspark_guard as guard, dspark_probe as probe, weight_io, round_stats
from fixtures import fixture
import scratch as prev


class Config(unittest.TestCase):
    def test_early_gate(self):
        for role in ("kv_producer", "kv_consumer"):
            for ep in range(16):
                cfg = fixture(ep, role).vllm_config
                for k in (3, 4, 5, 2, 6, 4.0, True):
                    cfg.speculative_config.num_speculative_tokens = k
                    ok = type(k) is int and k in (3,4,5)
                    self.assertEqual(guard.profile(cfg) == "dspark", ok)
                    with patch.object(weight_io.threading, "Thread"):
                        job = weight_io.start_early(dict(vllm_config=cfg, local_rank=ep%8))
                    self.assertEqual(job is not None, ok)
        cfg.speculative_config.num_speculative_tokens = 4
        cfg.speculative_config.num_speculative_tokens_per_batch_size = [(1,2,3)]
        self.assertNotEqual(guard.profile(cfg), "dspark")
        cfg.speculative_config.num_speculative_tokens_per_batch_size = None
        cfg.speculative_config.draft_model_config.hf_text_config.dspark_block_size = 4
        self.assertEqual(guard.profile(cfg), "draft_layout")


class Kernel(unittest.TestCase):
    def test_scratch(self):
        with patch.object(prev, "probe", probe):
            env = prev.upstream()
            prev.Probes("test_scratch_layout").test_scratch_layout()
        for k in (3,4,5):
            for decode in (True,False):
                for anchor in (True,False):
                    result = probe.run_scratch("cpu", lambda:None, env[probe.EXPAND],
                        env["build_dspark_swa_indices_triton"], [(32,1),(128,2048)],
                        128799, anchor, decode, k)
                    self.assertEqual((result["query"],result["context"]),(k+int(not anchor),k+1 if decode else 41))
                    self.assertEqual(env[probe.EXPAND].calls[-1][1]["num_speculative_tokens"], k)
                    self.assertEqual(env[probe.SWA].calls[-1][1]["BLOCK_COLS"], 256)
            for kernel in (probe.EXPAND,probe.SWA):
                with patch.object(env[kernel], "corrupt", True), self.assertRaises(RuntimeError):
                    probe.run_scratch("cpu", lambda:None, env[probe.EXPAND],
                        env["build_dspark_swa_indices_triton"], [(32,1)], 128799, True, True, k)

    def test_roles(self):
        env = prev.upstream()
        mod = NS(utils=NS(**{probe.EXPAND:env[probe.EXPAND]}),
            dspark_swa_indices=NS(build_dspark_swa_indices_triton=env["build_dspark_swa_indices_triton"]))
        for k in (3,4,5):
            for role in ("kv_producer","kv_consumer"):
                w = fixture(role=role)
                w.device, w.synchronize_device = "cpu", lambda:None
                w.vllm_config.speculative_config.num_speculative_tokens = k
                with patch.dict(sys.modules, {"vllm_ascend.ops.triton.spec_decode":mod}), \
                        patch.object(probe.inspect,"getsource",return_value="pass"), \
                        patch.object(probe,"layout",return_value=([(32,17)],128799,True)), \
                        patch.object(indexer_probe,"warmup_indexer",return_value={"elapsed_ms":[1,2]}) as idx:
                    self.assertEqual(probe.warmup(w)["status"], "source_changed")
                    with patch.object(probe,"reviewed",return_value=True):
                        self.assertEqual(probe.warmup(w)["k"], k)
                    self.assertEqual([a.args[1] for a in idx.call_args_list], [255,41] if role=="kv_producer" else [])


def step(req="chatcmpl-0123abcd-private", k=4):
    return NS(num_scheduled_tokens={req:k+1},total_num_scheduled_tokens=k+1,
              scheduled_spec_decode_tokens={req:list(range(k))})


class Timing(unittest.TestCase):
    def test_partial_pause(self):
        r = round_stats.Rounds(1,4)
        r.begin(step(), 0)
        r.execute, r.sample = 100, 100
        with self.assertLogs(round_stats.LOG) as lines:
            r.begin(step(),5_000_000_000)
        self.assertIn("round_pause dp=1 req=0123abcd k=4 cycle_us=5000000", lines.output[0])
        self.assertNotIn("private", lines.output[0])

    def test_contiguous(self):
        r = round_stats.Rounds(0,4)
        with self.assertLogs(round_stats.LOG) as lines:
            for i in range(65):
                r.begin(step(),i*75000000)
                r.execute, r.sample = 43000000, 28000000
        self.assertEqual(len(lines.output),1)
        self.assertIn("req=0123abcd k=4 n=64 cycle_us=75000 execute_us=43000 sample_us=28000 other_us=4000", lines.output[0])
        self.assertNotIn("private", lines.output[0])
        for invalid in (step(k=3),step("chatcmpl-0123abcd-other"),NS(num_scheduled_tokens={})):
            r.begin(step(),0)
            r.execute, r.sample = 1,1
            r.begin(invalid,4)
            self.assertFalse(r.rows)

    def test_mixin(self):
        class Base:
            def compile_or_warm_up_model(self):
                self._extra_echo = ""
                return 17
            def execute_model(self, output):
                return output
            def sample_tokens(self, out):
                return out
        class Worker(round_stats.RoundMixin,Base):
            pass
        for role in ("kv_consumer","kv_producer"):
            for rank in (0,1):
                w=Worker()
                vars(w).update(vars(fixture(rank,role)))
                w.model_runner=NS(use_async_scheduling=True)
                self.assertEqual(w.compile_or_warm_up_model(),17)
                self.assertEqual(w._rounds is not None,role=="kv_consumer" and rank==0)
                x=step(k=5)
                self.assertIs(w.execute_model(x),x)
                self.assertIs(w.sample_tokens(x),x)
                if w._rounds:
                    self.assertIsNotNone(w._rounds.sample)
                with patch.dict(os.environ, DS41_V11_TIMING="0"):
                    w.compile_or_warm_up_model()
                    self.assertIsNone(w._rounds)
