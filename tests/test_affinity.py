import asyncio
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/ds41_engram_v11"))
from affinity import PrefillAffinityMiddleware


def make_scope(metrics=None):
    core = NS(lb_engines=metrics if metrics is not None else [[0, 0, 0.0], [0, 0, 0.0]],
              core_engines=[b'\x00\x00', b'\x01\x00'], engine_ranks_managed=[0, 1],
              engine_inflight=Counter(), client_count=2)
    state = NS(vllm_config=NS(kv_transfer_config=NS(kv_role='kv_producer'),
                              parallel_config=NS(data_parallel_size=2)),
               engine_client=NS(engine_core=core))
    return dict(type='http', method='POST', path='/v1/chat/completions',
                headers=[(b'content-type', b'application/json')], app=NS(state=state))


def payload(sid='session-one'):
    return dict(session_id=sid, kv_transfer_params=dict(do_remote_decode=True))


def encoded(value):
    return json.dumps(value, ensure_ascii=False).encode('utf-8')


def rank(sid):
    return hashlib.sha256(sid.encode('utf-8')).digest()[0] % 2


def rank_headers(scope):
    return [v for k, v in scope['headers'] if k.lower() == b'x-data-parallel-rank']


async def exercise(scope, messages, app=None, enabled=None):
    incoming = iter(messages)
    seen = []
    calls = []

    async def receive():
        return next(incoming)

    async def downstream(s, r, send):
        calls.append(s)
        if app is not None:
            await app(s, r, send)
            return
        while True:
            message = await r()
            seen.append(message)
            if message['type'] == 'http.disconnect' or not message.get('more_body', False):
                break

    async def send(message):
        pass

    env = {} if enabled is None else {'DS41_AFFINITY_ENABLED': enabled}
    with patch.dict(os.environ, env):
        if enabled is None:
            os.environ.pop('DS41_AFFINITY_ENABLED', None)
        middleware = PrefillAffinityMiddleware(downstream)
    await middleware(scope, receive, send)
    return calls, seen


def request(body):
    return {'type': 'http.request', 'body': body, 'more_body': False}


class AffinityTests(unittest.IsolatedAsyncioTestCase):
    async def test_rank_and_scope_immutability(self):
        for sid in ('session-one', 'session-two', '会话-42'):
            with self.subTest(sid=sid):
                scope = make_scope()
                original_headers = list(scope['headers'])
                body = encoded(payload(sid))
                calls, seen = await exercise(scope, [request(body)])
                self.assertEqual(len(calls), 1)
                self.assertEqual(rank_headers(calls[0]), [str(rank(sid)).encode()])
                self.assertIn((b'x-data-parallel-rank', str(rank(sid)).encode()), calls[0]['headers'])
                self.assertEqual(scope['headers'], original_headers)
                self.assertEqual(b''.join(m.get('body', b'') for m in seen), body)

    async def test_process_independent_rank(self):
        script = '''import asyncio, sys
sys.path.insert(0, sys.argv[1])
from test_affinity import make_scope, payload, encoded, request, exercise, rank_headers
calls, _ = asyncio.run(exercise(make_scope(), [request(encoded(payload("会话-42")))]))
print(rank_headers(calls[0])[0].decode())
'''
        for seed in ('1', '9321'):
            env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONIOENCODING='utf-8')
            result = await asyncio.to_thread(subprocess.run,
                [sys.executable, '-B', '-c', script, str(Path(__file__).resolve().parent)],
                env=env, capture_output=True, text=True, encoding='utf-8', check=True)
            self.assertEqual(result.stdout.strip(), str(rank('会话-42')))

    async def test_gates_and_existing_header(self):
        cases = [dict(), payload(''), payload('  '), payload(42), payload(None),
                 payload('x' * 129), dict(session_id='x', kv_transfer_params={}),
                 dict(session_id='x', kv_transfer_params={'do_remote_decode': 1}),
                 dict(session_id='x', kv_transfer_params={'do_remote_decode': True, 'do_remote_prefill': True}),
                 dict(session_id='x', kv_transfer_params=None)]
        for value in cases:
            with self.subTest(value=value):
                scope = make_scope()
                calls, _ = await exercise(scope, [request(encoded(value))])
                self.assertEqual(calls[0]['headers'], scope['headers'])
        scope = make_scope()
        scope['headers'].append((b'X-Data-Parallel-Rank', b'1'))
        calls, _ = await exercise(scope, [request(encoded(payload()))])
        self.assertEqual(calls[0]['headers'], scope['headers'])
        for field, value in [('method', 'GET'), ('path', '/other'), ('type', 'websocket')]:
            scope = make_scope()
            scope[field] = value
            calls, _ = await exercise(scope, [request(encoded(payload()))])
            self.assertFalse(rank_headers(calls[0]))
        scope = make_scope()
        scope['headers'] = [(b'content-type', b'text/plain')]
        calls, _ = await exercise(scope, [request(encoded(payload()))])
        self.assertFalse(rank_headers(calls[0]))

    async def test_disabled_and_invalid_json(self):
        for body, enabled in [(encoded(payload()), '0'), (b'{broken', None), (b'\xff', None),
                              (b'[]', None), (b'null', None)]:
            with self.subTest(body=body, enabled=enabled):
                scope = make_scope()
                calls, seen = await exercise(scope, [request(body)], enabled=enabled)
                self.assertFalse(rank_headers(calls[0]))
                self.assertEqual(b''.join(m.get('body', b'') for m in seen), body)

    async def test_state_and_load_fallback(self):
        sid = 'session-one'
        busy = [[0, 0, 0.0], [0, 0, 0.0]]
        busy[rank(sid)] = [2, 3, .95]
        scopes = [make_scope(busy)]
        missing = make_scope()
        del missing['app'].state.engine_client
        scopes.append(missing)
        for attr, value in [('lb_engines', None), ('lb_engines', [[0, 0]]),
                            ('lb_engines', [[0, 0, 'bad'], [0, 0, 0]]),
                            ('core_engines', []), ('engine_ranks_managed', [])]:
            scope = make_scope()
            setattr(scope['app'].state.engine_client.engine_core, attr, value)
            scopes.append(scope)
        consumer = make_scope()
        consumer['app'].state.vllm_config.kv_transfer_config.kv_role = 'kv_consumer'
        scopes.append(consumer)
        dp1 = make_scope()
        dp1['app'].state.vllm_config.parallel_config.data_parallel_size = 1
        scopes.append(dp1)
        for scope in scopes:
            calls, _ = await exercise(scope, [request(encoded(payload(sid)))])
            self.assertFalse(rank_headers(calls[0]))

    async def test_equal_load_and_kv_alone_keep_rank(self):
        for metrics in ([[2, 3, .95], [2, 3, .95]], [[0, 0, .95], [0, 0, .95]],
                        [[0, 0, .95], [0, 0, 0.0]]):
            calls, _ = await exercise(make_scope(metrics), [request(encoded(payload()))])
            self.assertEqual(rank_headers(calls[0]), [str(rank('session-one')).encode()])

    async def test_score_gap_boundary_and_read_only_counters(self):
        sid = 'session-one'
        target = rank(sid)
        for load, inject in [([2, 0, .5], True), ([3, 0, .5], False),
                             ([1, 0, 1.0], False)]:
            metrics = [[0, 0, .5], [0, 0, .5]]
            metrics[target] = load
            scope = make_scope(metrics)
            core = scope['app'].state.engine_client.engine_core
            before = deepcopy(vars(core))
            calls, _ = await exercise(scope, [request(encoded(payload(sid)))])
            self.assertEqual(bool(rank_headers(calls[0])), inject)
            self.assertEqual(vars(core), before)

        # client_count * inflight dominates the reported queue counts.
        scope = make_scope([[0, 0, .5], [0, 0, .5]])
        core = scope['app'].state.engine_client.engine_core
        core.engine_inflight[core.core_engines[target]] = 2
        before = deepcopy(vars(core))
        calls, _ = await exercise(scope, [request(encoded(payload(sid)))])
        self.assertFalse(rank_headers(calls[0]))
        self.assertEqual(vars(core), before)

    async def test_chunk_replay_and_disconnect(self):
        body = encoded(payload())
        chunks = [{'type': 'http.request', 'body': body[:9], 'more_body': True},
                  {'type': 'http.request', 'body': body[9:], 'more_body': False}]
        calls, seen = await exercise(make_scope(), chunks)
        self.assertTrue(rank_headers(calls[0]))
        self.assertEqual(b''.join(m.get('body', b'') for m in seen), body)
        partial = [chunks[0], {'type': 'http.disconnect'}]
        calls, seen = await exercise(make_scope(), partial)
        self.assertFalse(rank_headers(calls[0]))
        self.assertEqual(seen[-1]['type'], 'http.disconnect')
        self.assertEqual(b''.join(m.get('body', b'') for m in seen), body[:9])

    async def test_receive_continues_after_replayed_body(self):
        body = encoded(payload())
        disconnect = {'type': 'http.disconnect'}

        async def downstream(scope, receive, send):
            self.assertTrue(rank_headers(scope))
            self.assertEqual((await receive())['body'], body)
            self.assertEqual(await receive(), disconnect)

        calls, _ = await exercise(make_scope(), [request(body), disconnect], app=downstream)
        self.assertEqual(len(calls), 1)

    async def test_large_actual_body_bypasses(self):
        value = payload()
        value['prompt'] = 'x' * (8 * 1024 * 1024 + 1)
        body = encoded(value)
        scope = make_scope()
        calls, seen = await exercise(scope, [request(body)])
        self.assertFalse(rank_headers(calls[0]))
        self.assertEqual(b''.join(m.get('body', b'') for m in seen), body)

    async def test_buffer_limit_preserves_unread_tail(self):
        chunks = [{'type': 'http.request', 'body': b' ', 'more_body': True}] * 1024
        chunks.append(request(encoded(payload())))
        calls, seen = await exercise(make_scope(), chunks)
        self.assertFalse(rank_headers(calls[0]))
        self.assertEqual(seen, chunks)

    async def test_cancelled_read_releases_slot(self):
        async def cancelled():
            raise asyncio.CancelledError()

        async def downstream(*args):
            self.fail("cancelled receive should propagate")

        with patch.dict(os.environ, {'DS41_AFFINITY_ENABLED': '1'}):
            middleware = PrefillAffinityMiddleware(downstream)
        with self.assertRaises(asyncio.CancelledError):
            await middleware(make_scope(), cancelled, None)
        self.assertEqual(middleware.readers, 0)

    async def test_downstream_error_propagates_once(self):
        async def fail(s, receive, send):
            raise RuntimeError('downstream failure')

        count = 0

        async def counted(s, receive, send):
            nonlocal count
            count += 1
            await fail(s, receive, send)

        with self.assertRaisesRegex(RuntimeError, 'downstream failure'):
            await exercise(make_scope(), [request(encoded(payload()))], app=counted)
        self.assertEqual(count, 1)

    async def test_concurrent_requests_are_independent(self):
        scope = make_scope()
        ids = [f'concurrent-{i}' for i in range(16)]

        async def downstream(s, receive, send):
            await asyncio.sleep(0)
            message = await receive()
            sid = json.loads(message['body'])['session_id']
            self.assertEqual(rank_headers(s), [str(rank(sid)).encode()])

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('DS41_AFFINITY_ENABLED', None)
            middleware = PrefillAffinityMiddleware(downstream)

        async def run(sid):
            messages = iter([request(encoded(payload(sid)))])

            async def receive():
                await asyncio.sleep(0)
                return next(messages)

            async def send(message):
                pass

            await middleware(scope, receive, send)

        await asyncio.gather(*(run(sid) for sid in ids))
        self.assertFalse(rank_headers(scope))

    async def test_reader_limit_passes_through(self):
        scope = make_scope()
        started = asyncio.Event()
        release = asyncio.Event()
        readers = 0
        results = []

        async def downstream(s, receive, send):
            results.append(bool(rank_headers(s)))
            await receive()

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('DS41_AFFINITY_ENABLED', None)
            middleware = PrefillAffinityMiddleware(downstream)

        async def run(block):
            first = True

            async def receive():
                nonlocal first, readers
                if first:
                    first = False
                    if block:
                        readers += 1
                        if readers == 16:
                            started.set()
                        await release.wait()
                    return request(encoded(payload()))
                return {'type': 'http.disconnect'}

            async def send(message):
                pass

            await middleware(scope, receive, send)

        tasks = [asyncio.create_task(run(True)) for _ in range(16)]
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            await run(False)
            self.assertEqual(results, [False])
        finally:
            release.set()
            await asyncio.gather(*tasks)
        self.assertEqual(results.count(True), 16)

    async def test_logs_do_not_expose_secrets(self):
        sid, token, prompt = 'private-session-123', 'private-token-456', 'private-prompt-789'
        scope = make_scope()
        scope['headers'].append((b'authorization', ('Bearer ' + token).encode()))
        value = payload(sid)
        value['messages'] = [{'role': 'user', 'content': prompt}]
        with self.assertLogs('vllm.ds41_affinity', level='INFO') as records:
            await exercise(scope, [request(encoded(value))])
        output = '\n'.join(records.output)
        self.assertIn('reason=affinity', output)
        for secret in (sid, token, prompt):
            self.assertNotIn(secret, output)


if __name__ == '__main__':
    unittest.main()
