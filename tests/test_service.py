import asyncio
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parents[1]


sys.path.insert(0, str(HERE / "build_tools"))
import middleware as build
import stage
from types import ModuleType
affinity = ModuleType("affinity")
exec(compile(build.candidate(), "affinity.py", "exec"), vars(affinity))


def state(index=0, role="kv_producer", dp=2, residence=False):
    cfg = NS(kv_transfer_config=NS(kv_role=role), parallel_config=NS(data_parallel_size=dp),
             observability_config=NS(kv_cache_metrics=residence))
    return NS(engine_client=NS(engine_core=NS(client_index=index)),
              vllm_config=cfg, log_stats=True)


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def lifespan(self, s, fail=False):
        events = []
        scope = {"type": "lifespan", "app": NS(state=s)}

        async def app(scope, receive, send):
            await send({"type": "lifespan.startup.complete"})
            if fail:
                raise RuntimeError("shutdown")
            await send({"type": "lifespan.shutdown.complete"})

        async def send(message):
            events.append(message["type"])

        await affinity.PrefillAffinityMiddleware(app)(scope, None, send)
        self.assertEqual(events, ["lifespan.startup.complete", "lifespan.shutdown.complete"])

    async def test_only_api_zero_owns_monitor(self):
        with patch.dict(os.environ, {"DS41_PREFIX_MONITOR": "1"}), \
                patch.object(affinity.threading, "Thread") as thread:
            for s in [state(1), state(dp=1), state(role="kv_consumer"), NS()]:
                await self.lifespan(s)
            thread.assert_not_called()
            await self.lifespan(state())
            thread.assert_called_once()
            args = thread.call_args.kwargs
            self.assertTrue(args["daemon"])
            self.assertIsNone(args["kwargs"]["observe"])
            self.assertIs(args["target"], affinity._run_prefix_monitor)
            self.assertTrue(args["args"][0].is_set())

    async def test_optional_histograms_and_stop_on_error(self):
        with patch.dict(os.environ, {"DS41_PREFIX_MONITOR": "1", "DS41_AFFINITY_ENABLED": "0"}), \
                patch.object(affinity.threading, "Thread") as thread:
            with self.assertRaisesRegex(RuntimeError, "shutdown"):
                await self.lifespan(state(residence=True), fail=True)
            args = thread.call_args.kwargs
            self.assertIsInstance(args["kwargs"]["observe"], affinity._Residence)
            self.assertTrue(args["args"][0].is_set())

    async def test_start_error_and_missing_state_are_nonfatal(self):
        s = state()
        del s.engine_client.engine_core.client_index
        with patch.dict(os.environ, {"DS41_PREFIX_MONITOR": "1"}), \
                self.assertLogs(affinity._PREFIX_LOG, "WARNING") as output, \
                patch.object(affinity.threading, "Thread", side_effect=OSError("private")):
            await self.lifespan(state())
            await self.lifespan(s)
        self.assertNotIn("private", str(output.output))
        self.assertIn("OSError", str(output.output))
        self.assertIn("AttributeError", str(output.output))

    async def test_disabled_no_thread(self):
        with patch.dict(os.environ, {"DS41_PREFIX_MONITOR": "0"}), \
                patch.object(affinity.threading, "Thread") as thread:
            await self.lifespan(state())
            thread.assert_not_called()

    async def test_no_monitor_on_http_and_failed_startup(self):
        async def app(scope, receive, send):
            if scope["type"] == "lifespan":
                await send({"type": "lifespan.startup.failed"})
        async def send(message):
            pass
        middleware = affinity.PrefillAffinityMiddleware(app)
        with patch.object(affinity, "_start_monitor") as monitor:
            await middleware({"type": "lifespan", "app": NS(state=state())}, None, send)
            await middleware({"type": "http", "method": "GET"}, None, send)
            monitor.assert_not_called()


class ReleaseTests(unittest.TestCase):
    def test_exact_base_and_manifest(self):
        raw = build.candidate()
        self.assertTrue(raw.replace(build.LIFESPAN, b"").startswith(build.V1.read_bytes()))
        self.assertEqual(stage.AFFINITY_SHA256, sha256(raw).hexdigest())

    def test_v11_and_v12_shape(self):
        files = stage.compact(stage.validate(), 4)
        for version in (11, 12):
            if version == 12:
                files = {k: v.replace(b"ds41_engram_v11", b"ds41_engram_v12")
                         for k, v in files.items()}
                files["experimental.py"] = b"# independent worker"
            normal = build.overlay(files)
            optional = build.overlay(files, residence=True)
            self.assertEqual({n for n in normal if normal[n] != files[n]}, {"affinity.py"})
            self.assertEqual({n for n in optional if optional[n] != normal[n]}, {"prefill-k4.yaml"})
            self.assertTrue(optional["prefill-k4.yaml"].endswith(build.RESIDENCE))
            with self.assertRaises(ValueError):
                build.overlay(normal)


if __name__ == "__main__":
    unittest.main()
