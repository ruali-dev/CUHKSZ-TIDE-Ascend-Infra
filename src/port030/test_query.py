"""CPU contract tests against the extracted, unmodified Ascend V1 source."""
import ast
import copy
import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
from unittest.mock import patch

import torch

from . import Port030Mixin, _capture_scope, _validate, gate, query, swa

ROOT = Path(os.environ["DS41_SOURCE_030"])
ASC = ROOT / "vllm_ascend"


def _native(draft):
    path = ASC / "spec_decode/llm_base_proposer.py"
    wanted = {"_run_merged_draft", "_split_draft_outputs"}
    body = [n for n in ast.walk(ast.parse(path.read_text("utf8")))
            if isinstance(n, ast.FunctionDef) and n.name in wanted]
    ns = dict(torch=torch, SamplingMetadata=object, lmhead_tp_enable=lambda: False)
    exec(compile(ast.Module(body, []), str(path), "exec"), ns)
    return MethodType(ns["_run_merged_draft"], draft)


class _Model:
    def __init__(self, events):
        self.events = events

    def __call__(self, input_ids, positions, inputs_embeds):
        self.events.append("native")
        return (input_ids + positions).view(-1, 1).float()

    def compute_draft_logits(self, hidden):
        self.events.append("logits")
        return -(hidden.remainder(17) - torch.arange(17)).square()

    def markov_embed(self, ids):
        self.events.append("markov")
        return ids[:, None]

    def markov_bias(self, emb):
        return (emb == torch.arange(17)).float() * 2


def _ctx(metadata, k):
    return NS(attn_metadata=metadata, num_tokens=k, max_tokens_across_dp=k, padded_num_tokens=8,
              moe_comm_type="MC2", moe_comm_method=object(), mc2_mask=torch.ones(8, dtype=torch.bool),
              use_mega_moe=False, is_draft_model=True, is_draft_model_prefill=False,
              eplb_heat_collection_status=False, cudagraph_runtime_mode="NONE",
              capturing=False, in_profile_run=False)


def _metadata(k):
    return NS(cache_kind="swa", num_actual_tokens=k, num_input_tokens=k, num_reqs=1,
              num_actual_reqs=1, num_prefills=0, causal=False, ori_mask_mode=0,
              ori_win_left=127, ori_win_right=0, storage_block_size=128,
              block_table=torch.zeros(1, 8, dtype=torch.int32), query_start_loc=torch.tensor([0, k]),
              seq_lens=torch.tensor([k]), slot_mapping=torch.full((k, 2), -1),
              ori_sparse_indices=torch.zeros(k, 1, 8), ori_topk_length=torch.ones(k),
              smla_metadata=torch.zeros(8), cos={"rope": torch.ones(k)}, sin={"rope": torch.zeros(k)})


class QueryTest(unittest.TestCase):
    width = 4

    def setUp(self):
        k = self.width
        self.events = events = []
        model = _Model(events)
        d = self.d = NS(model=model, method="dspark", input_ids=torch.arange(k),
                        positions=torch.arange(k), runner=None, _share_mtp_indices=False,
                        num_speculative_tokens=k, parallel_drafting=True, dynamic_spec=None,
                        _enable_probabilistic_draft_probs=False, _context_slot_mapping_buffers=[],
                        _dspark_seed_buffer=torch.tensor([1]), _dspark_draft_buffer=torch.zeros(1, k + 1, dtype=torch.long),
                        build_model_inputs_first_pass=lambda *args: events.append("context"))
        d._get_positions = lambda n: d.positions[:n]
        g = self.g = query.QueryGraph.__new__(query.QueryGraph)
        g.model = model
        g.draft = d
        g.original = _native(d)
        g.bound = d._runnable = query._bind(g.original, g.route)
        self.m = _metadata(k)
        self.ctx = ctx = _ctx({"layer": self.m}, k)
        g.context = lambda: ctx
        g.wait = lambda group: events.append(("wait", group))
        self.cache = NS(kv_cache=[torch.zeros(5)])
        self.args = dict(input_ids=torch.zeros(k, dtype=torch.long),
                         positions=torch.zeros(k, dtype=torch.long), inputs_embeds=None)
        output = torch.empty(k, 1)

        def replay():
            events.append("replay")
            output[:, 0].copy_(self.args["input_ids"] + self.args["positions"])

        self.graph = NS(replay=replay)
        g.buckets = {False: query._Bucket(ctx, {"layer": "rope"}, self.args, self.graph, output,
                                         [self.cache], entry_key=query._signature(ctx))}
        self.npu = patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: False), create=True)
        self.npu.start()
        self.addCleanup(self.npu.stop)

    def run_step(self, fn, prefill=False):
        k = self.width
        return fn(k, 1, torch.arange(k), self.d.positions, None,
                  [self.ctx.attn_metadata], k, is_prefill=prefill).clone()

    def test_native_loop_and_changing_requests(self):
        query.verify_sources(ASC)
        for rejected, offset in [(0, 100), (3, 104), (1, 4), (self.width, 999990)]:
            self.d.positions.copy_(torch.arange(self.width) + offset - rejected)
            self.d.input_ids.add_(3)
            self.d._dspark_seed_buffer.fill_(offset % 17)
            current = copy.copy(self.m)
            current.seq_lens.fill_(offset + self.width - rejected)
            current.slot_mapping.fill_(offset)
            current.block_table = torch.full_like(current.block_table, offset)
            self.ctx.attn_metadata = {"layer": current}
            expected = self.run_step(self.g.original)
            self.events.clear()
            actual = self.run_step(self.d._runnable)
            self.assertTrue(torch.equal(expected, actual))
            self.assertTrue(torch.equal(self.m.block_table, current.block_table))
            self.assertEqual(self.events, ["context", ("wait", id(current.smla_metadata)),
                                           "replay", "logits"] + ["markov"] * self.width)

    def test_dynamic_fallback(self):
        k = self.width
        for obj, attr, value in [
            (self.ctx, "mc2_mask", self.ctx.mc2_mask.clone()), (self.ctx, "moe_comm_type", "ALLGATHER"),
            (self.ctx, "attn_metadata", {}), (self.ctx, "in_profile_run", True), (self.ctx, "capturing", True),
            (self.cache, "kv_cache", [torch.ones(5)]), (self.m, "num_reqs", 2),
            (self.m, "causal", True), (self.m, "cos", {"rope": torch.ones(k)}),
            (self.m, "num_actual_tokens", 3), (self.m, "slot_mapping", self.m.slot_mapping.clone()),
            (self.m, "smla_metadata", self.m.smla_metadata.clone()),
            (self.m, "block_table", torch.zeros(1, 3)), (self.m, "ori_win_left", 1),
        ]:
            with self.subTest(attr=attr), patch.object(obj, attr, value):
                self.events.clear()
                self.run_step(self.d._runnable)
                self.assertEqual(self.events[:3], ["context", "native", "logits"])
        self.events.clear()
        self.run_step(self.d._runnable, prefill=True)
        self.assertIn("native", self.events)

    def test_idle_is_distinct(self):
        self.ctx.attn_metadata = None
        graph = NS(replay=lambda: self.events.append("idle"))
        self.g.buckets[True] = query._Bucket(self.ctx, {}, self.args, graph, torch.zeros(self.width, 1), [],
                                            entry_key=query._signature(self.ctx))
        self.run_step(self.d._runnable)
        self.assertEqual(self.events[:3], ["context", "idle", "logits"])

    def test_no_retry_after_replay_failure(self):
        def fail():
            raise RuntimeError("device failure")
        self.graph.replay = fail
        with self.assertRaisesRegex(RuntimeError, "device failure"):
            self.run_step(self.d._runnable)
        self.assertNotIn("native", self.events)

    def test_capture_vs_entry_and_canary(self):
        # 0.30 routed_experts changes the context's comm method during forward.
        # Use a fresh context for every warmup, capture and test replay.
        final_method = object()
        state = NS(recording=False)

        @contextmanager
        def scope(metadata, config, **opts):
            state.ctx = copy.copy(self.ctx)
            state.ctx.attn_metadata = metadata
            state.ctx.moe_comm_method = None
            yield

        @contextmanager
        def capture(graph, stream):
            state.recording = True
            yield
            state.recording = False

        class Graph:
            def replay(self):
                self.output.copy_(self.inputs["input_ids"][:, None].float())

        graph = Graph()
        def model(**args):
            state.ctx.moe_comm_method = final_method
            out = args["input_ids"][:, None].float()
            if state.recording:
                graph.inputs, graph.output = args, out
            return out

        draft = NS(model=model, device="cpu", num_query_per_req=self.width, input_ids=self.d.input_ids,
                   positions=self.d.positions, vllm_config=object())
        modules = {
            "vllm.forward_context": NS(get_forward_context=lambda: state.ctx),
            "vllm_ascend.ascend_forward_context": NS(MoECommType=NS(MC2="MC2"), set_ascend_forward_context=scope),
        }
        with patch.dict(sys.modules, modules), patch.object(torch, "npu", NS(NPUGraph=lambda: graph, graph=capture)):
            for md, names in [(self.ctx.attn_metadata, {"layer": "rope"}), (None, {})]:
                bucket = query._capture(draft, md, names, [], object())
                args, live = query._test_inputs(draft, bucket, 1, False)
                self.assertTrue(torch.equal(query._test_forward(draft, bucket, args, live, replay=True),
                                            torch.ones(self.width, 1)))
                self.assertIs(state.ctx.moe_comm_method, final_method)
                with patch.object(graph, "replay", lambda: None):
                    out = query._test_forward(draft, bucket, args, live, replay=True)
                    self.assertTrue(torch.isnan(out).all())

    def test_close_and_pin(self):
        with self.assertRaisesRegex(RuntimeError, "Unreviewed"):
            query._bind(MethodType(_Model.markov_embed, self.d), None)
        self.g.close()
        self.g.close()
        self.assertIs(self.d._runnable, self.g.original)

    def _startup(self, fault=None, dp=0):
        from contextlib import nullcontext
        k, g, state = self.width, self.g, NS(recording=None, calls=[], contexts=[])
        d = self.d
        g.width = d.num_query_per_req = k
        d.runner, d.device, d.vllm_config = NS(dp_rank=dp, tp_rank=0), "cpu", NS()
        d.parallel_drafting_token_id = 16
        expert = NS(ascend_shared_experts=None, quant_type="W4A8")
        real_md = self.m
        def fixture(draft, count, *, offset=0):
            item = copy.copy(real_md)
            item.block_table = torch.zeros_like(real_md.block_table)
            item.seq_lens.fill_(count + offset)
            item.cos["rope"].fill_(offset)
            return {"layer": item}

        @contextmanager
        def scope(md, cfg, **kwargs):
            state.ctx = copy.copy(self.ctx)
            state.ctx.attn_metadata = md
            yield

        @contextmanager
        def capture(graph, stream):
            state.recording = graph
            yield
            state.recording = None

        class Model:
            model = NS(hidden_size=4, use_sequence_parallel_moe=False,
                       layers={"0": NS(mlp=NS(experts=expert))})

            def __call__(self, **args):
                state.calls.append("C" if state.recording else "N")
                ids = args["input_ids"]
                result = ids[:, None].float().expand(-1, 4).clone().bfloat16()
                if fault == "r2" and len(state.calls) % 2 == 0:
                    result[:, :2] += 0.09375
                if fault == "native_nan" and len(state.calls) == 1:
                    result[0, 0] = float("nan")
                if state.recording:
                    state.recording.args = args
                    state.recording.output = result
                    state.recording.idle = state.ctx.attn_metadata is None
                return result

        class Graph:
            def replay(self):
                state.calls.append("G")
                state.contexts.append((self.idle, self.args["input_ids"][0].item(),
                                       self.args["positions"][0].item()))
                if fault == "device":
                    raise RuntimeError("device failure")
                if fault == "skip":
                    return
                self.output.copy_(self.args["input_ids"][:, None])
                if fault == "r2":
                    self.output[:, :2] += 0.0625 if len(state.calls) % 3 else 0.125
                elif fault == "frozen":
                    self.output.fill_(1)
                elif fault == "inf":
                    self.output[0, 0] = float("inf")
                elif fault == "metadata":
                    real_md.ori_topk_length.add_(1)
                elif fault == "positions":
                    self.args["positions"].fill_(0)
                elif fault == "table" and state.ctx.attn_metadata is not None:
                    state.ctx.attn_metadata["layer"].block_table.fill_(3)

        g.model = d.model = Model()
        def vote(local):
            state.vote = local
            if fault == "remote":
                local[1] += 1
            if fault == "remote_warn":
                local[4] += 1
            return local

        modules = {
            "vllm.forward_context": NS(get_forward_context=lambda: state.ctx),
            "vllm_ascend.ascend_forward_context": NS(MoECommType=NS(MC2="MC2"), set_ascend_forward_context=scope),
            "vllm_ascend.worker.model_runner_v1": NS(graph_capture=lambda dev: nullcontext(
                NS(stream=NS(synchronize=lambda: None)))),
        }
        g.buckets = {}
        self.state = state
        with patch.dict(sys.modules, modules), patch.object(torch, "npu", NS(NPUGraph=Graph, graph=capture)), \
             patch.object(query, "_fixture", fixture), patch.object(query, "_ep_failures", vote):
            g.buckets = g._validated_pair({"layer": "rope"}, [])
        return state

    def test_capture_before_serving_and_changed_inputs(self):
        for dp in (0, 1):
            with self.subTest(dp=dp), self.assertLogs("vllm.engram_warmup", level="INFO") as logs:
                state = self._startup(dp=dp)
            self.assertEqual(state.vote, [0] * 5)
            self.assertEqual("".join(state.calls), "N" * 8 + "NNCNNC" + "G" * 9 + "N")
            self.assertEqual(state.contexts[:3], [(bool(dp), t, 0) for t in [1, 2, 1]])
            self.assertEqual(state.contexts[3:6], [(not dp, t, 0) for t in [2, 1, 2]])
            self.assertEqual(state.contexts[-1], (False, 3, 7))
            self.assertEqual(self.m.seq_lens.item(), self.width)
            self.assertIn("structural=pass", logs.output[-1])
            self.assertIn("numeric_warn=0", logs.output[-1])

    def test_r2_style_drift_warns_and_arms_both_graphs(self):
        for fault in ("r2", "remote_warn"):
            with self.subTest(fault=fault), self.assertLogs("vllm.engram_warmup", level="WARNING") as logs:
                state = self._startup(fault)
            self.assertEqual(state.vote, [0, 0, 0, 0, 1])
            self.assertEqual(set(self.g.buckets), {False, True})
            self.assertIn("structural=pass", logs.output[-1])
            self.assertIn("numeric_warn=1", logs.output[-1])
            self.assertEqual(state.calls.count("C"), 2)
            if fault == "r2":
                self.assertIn("NN=50.00%", logs.output[-1])

    def test_structural_faults_reject_both_graphs_on_every_rank(self):
        for fault, bit in (("native_nan", 1), ("skip", 1), ("inf", 1), ("metadata", 2),
                           ("positions", 2), ("table", 2), ("frozen", 3), ("remote", 1)):
            with self.subTest(fault=fault), self.assertRaisesRegex(RuntimeError, "structural=fail"):
                self._startup(fault)
            self.assertEqual(self.state.vote[bit], 1)
            self.assertEqual(self.state.calls.count("G"), 9)
            self.assertEqual(self.g.buckets, {})

    def test_startup_device_error_is_never_retried(self):
        with self.assertRaisesRegex(RuntimeError, "device failure"):
            self._startup("device")
        self.assertEqual(self.state.calls.count("G"), 1)
        self.assertEqual(self.g.buckets, {})

    def test_layout_and_nonfinite_are_independent(self):
        x = torch.ones(self.width, 5120, dtype=torch.bfloat16)
        for y in (x[:, :1], x.float(), x.long()):
            self.assertEqual(query._output_faults([x, y], self.width, 5120), (True, False))
        for value in (float("nan"), float("inf"), -float("inf")):
            self.assertEqual(query._output_faults([x, x * value], self.width, 5120), (False, True))

    def test_ep_host_vote(self):
        import torch.distributed as dist
        group = NS(cpu_group=object(), world_size=16)
        mod = NS(get_ep_group=lambda: group)
        def vote(t, op, group):
            self.assertEqual(t.device.type, "cpu")
            self.assertIs(op, dist.ReduceOp.SUM)
            t.add_(torch.tensor([15, 1, 0]))
        with patch.dict(sys.modules, {"vllm.distributed.parallel_state": mod}), \
             patch.object(dist, "get_world_size", return_value=16), patch.object(dist, "all_reduce", vote):
            self.assertEqual(query._ep_failures([1, 0, 0]), [16, 1, 0])
            group.world_size = 8
            with self.assertRaisesRegex(RuntimeError, "EP16"):
                query._ep_failures([0])


class QueryK5Test(QueryTest):
    width = 5


def _runner():
    p = NS(tensor_parallel_size=8, data_parallel_size=2, pipeline_parallel_size=1,
           prefill_context_parallel_size=1, decode_context_parallel_size=1, enable_expert_parallel=True)
    s = NS(method="dspark", num_speculative_tokens=4, enforce_eager=True)
    return NS(is_kv_consumer=True, is_kv_producer=False, vllm_config=NS(parallel_config=p, speculative_config=s))


class WorkerTest(unittest.TestCase):
    def test_width_contract(self):
        runner = _runner()
        spec = runner.vllm_config.speculative_config
        head = NS(dspark_block_size=5)
        spec.draft_model_config = NS(hf_text_config=head)
        for k in (4, 5):
            spec.num_speculative_tokens = k
            draft = NS(num_speculative_tokens=k, num_query_per_req=k, sample_from_anchor=True,
                       _dspark_draft_buffer=torch.zeros(2, k + 1))
            _validate(runner, ("query",))
            self.assertEqual(query._query_width(draft, spec), k)
            for key, value in [("num_speculative_tokens", 9 - k), ("num_query_per_req", k + 1),
                               ("sample_from_anchor", False), ("_dspark_draft_buffer", torch.zeros(2, k))]:
                with patch.object(draft, key, value), self.assertRaises(RuntimeError):
                    query._query_width(draft, spec)
            with patch.object(head, "dspark_block_size", 4), self.assertRaises(RuntimeError):
                query._query_width(draft, spec)
        for bad in (3, 6, 5.0, True):
            spec.num_speculative_tokens = bad
            with self.assertRaises(RuntimeError):
                _validate(runner, ("query",))
        spec.num_speculative_tokens = 5
        spec.num_speculative_tokens_per_batch_size = {1: 5}
        with self.assertRaises(RuntimeError):
            _validate(runner, ("query",))

    def test_unmodified_default_and_p(self):
        class Base:
            def load_model(self):
                return "loaded"

            def compile_or_warm_up_model(self):
                return "warm"

        class Worker(Port030Mixin, Base):
            pass

        w = Worker()
        self.assertEqual(w.load_model(), "loaded")
        w.model_runner = _runner()
        w.port030_features = ("gate", "swa", "query")
        w.model_runner.is_kv_producer = True
        self.assertEqual(w.load_model(), "loaded")
        self.assertEqual(w.compile_or_warm_up_model(), "warm")
        self.assertFalse(hasattr(w, "_port030"))
        w.model_runner.vllm_config.parallel_config.tensor_parallel_size = 1
        with self.assertRaises(RuntimeError):
            _validate(w.model_runner, w.port030_features)

    def test_mro_and_rollback(self):
        events = []

        class Base:
            def load_model(self):
                events.append("load")

            def compile_or_warm_up_model(self):
                events.append("warm")
                return self.model_runner.capture_model()

        class Worker(Port030Mixin, Base):
            model_runner = _runner()
            port030_features = ("gate", "swa", "query")

        def handle(name):
            events.append(name)
            return NS(close=lambda: events.append("-" + name), prepare=lambda: events.append("capture") or 20)

        with patch.object(sys.modules[__package__], "_runtime"), \
             patch.object(gate, "install", lambda r: handle("gate")), \
             patch.object(swa, "install", lambda r: handle("swa")), \
             patch.object(query, "QueryGraph", lambda r: handle("query")):
            w = Worker()
            original = w.model_runner.capture_model = lambda: events.append("main") or 150
            w.load_model()
            self.assertEqual(w.compile_or_warm_up_model(), 170)
            self.assertIs(w.model_runner.capture_model, original)
            w.close_port030()
            self.assertEqual(events, ["load", "gate", "swa", "query", "warm", "main", "capture",
                                      "-query", "-swa", "-gate"])
            events.clear()
            with patch.object(query, "QueryGraph", side_effect=RuntimeError("mismatch")):
                with self.assertRaisesRegex(RuntimeError, "mismatch"):
                    w.load_model()
            self.assertEqual(events, ["load", "gate", "swa", "-swa", "-gate"])

    def test_restore_on_startup_failure(self):
        class Runner:
            def capture_model(self):
                return 123

        r = Runner()
        with self.assertRaisesRegex(RuntimeError, "Expected V1"):
            with _capture_scope(r, NS()):
                pass
        self.assertNotIn("capture_model", vars(r))
        with self.assertRaises(ZeroDivisionError):
            with _capture_scope(r, NS(prepare=lambda: 1 / 0)):
                r.capture_model()
        self.assertEqual(r.capture_model(), 123)
