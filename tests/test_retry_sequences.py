"""Synthetic responses and fake owned desktops: no model/GUI requests."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from harness2.backend import EnvironmentError, RemoteOSWorldBackend
from harness2.config import HarnessConfig, matrix
from harness2.protocol import ToolCall, ProtocolError, decode_calls, encode
from harness2.prompt import COMMON, CONTRACTS, render_prompt
from harness2.provider import ModelResponse, ProviderError, ChatCompletionProvider
from harness2.runner import run_episode
from harness2.tools import ToolGroup
from test_benchmark import png


def response(calls, contract):
    if contract == 'native_tool_calls':
        raw = []
        for i, call in enumerate(calls):
            item = encode(call, contract); item['id'] = f'call_{i}'; item['index'] = i; raw.append(item)
        return ModelResponse(tool_calls=raw, assistant_message={'role': 'assistant', 'content': '', 'tool_calls': raw})
    if contract in ('xml_tool_call', 'python_block', 'json_block'):
        text = '\n'.join(encode(c, contract) for c in calls)
    else:
        text = json.dumps([json.loads(encode(c, contract)) for c in calls])
    return ModelResponse(content=text, assistant_message={'role': 'assistant', 'content': text})


class Provider:
    def __init__(self, responses): self.responses = iter(responses); self.inputs = []
    def payload(self, messages, tools=None): return {'messages': messages, 'tools': tools}
    def complete(self, messages, tools=None):
        self.inputs.append(copy.deepcopy(self.payload(messages, tools)))
        value = next(self.responses)
        if isinstance(value, Exception): raise value
        return value


class Backend:
    def __init__(self, fail_at=None):
        self.calls = []; self.closed = False; self.grades = 0; self.fail_at = fail_at
        self.image = png(); self.next_image = png('blue')
    def reset(self, task): return self.image
    def observe(self): raise AssertionError('format retries must not request another image')
    def execute(self, plan):
        self.calls.append(plan)
        if len(self.calls) == self.fail_at: raise EnvironmentError('action timeout', 'execute', {'error_type': 'ReadTimeout'})
        return self.next_image, {'status': 'executor_returned'}
    def evaluate(self): self.grades += 1; return .75
    def close(self): self.closed = True


def run(config, provider, backend, output):
    return run_episode(config, {'id': 'fixture', 'instruction': 'synthetic task'}, provider, backend, output)


class FormatRetries(unittest.TestCase):
    def test_failed_attempts_never_enter_any_contract_or_history(self):
        for contract in ('text_json', 'xml_tool_call', 'native_tool_calls'):
            for history in ('full', 'recent_k', 'step_brief'):
                with self.subTest(contract=contract, history=history), tempfile.TemporaryDirectory() as td:
                    good = response([ToolCall('click', {'x': 10, 'y': 20})], contract)
                    bad = ModelResponse(content='DO_NOT_REPLAY_THIS_INVALID_OUTPUT', usage={'total_tokens': 10})
                    final = response([ToolCall('finish', {'status': 'done'})], contract); final.usage = {'total_tokens': 20}
                    provider = Provider([good, bad, bad, final]); backend = Backend()
                    result = run(HarnessConfig(contract, 'primitive', 1, history, max_decisions=2), provider, backend, Path(td)/'episode')
                    self.assertEqual(result['score'], .75); self.assertEqual(result['protocol_errors'], 2)
                    self.assertEqual(result['decisions'], 2); self.assertEqual(result['model_requests'], 4)
                    self.assertEqual(result['usage']['total_tokens'], 40)
                    self.assertEqual(provider.inputs[1], provider.inputs[2]); self.assertEqual(provider.inputs[2], provider.inputs[3])
                    self.assertNotIn('DO_NOT_REPLAY', json.dumps(provider.inputs))
                    self.assertEqual(len(backend.calls), 2); self.assertEqual(backend.grades, 1); self.assertTrue(backend.closed)
                    folder = Path(td)/'episode/decision_002'
                    self.assertEqual(len(list(folder.glob('format_attempt_*/response.json'))), 3)
                    self.assertEqual((folder/'observation.png').read_bytes(), backend.next_image)
                    self.assertEqual(len({json.loads(p.read_text())['sha256'] for p in folder.glob('format_attempt_*/request_reference.json')}), 1)

    def test_three_failures_score_zero_without_grader_or_actions(self):
        for contract in ('text_json', 'xml_tool_call', 'native_tool_calls'):
            with self.subTest(contract=contract), tempfile.TemporaryDirectory() as td:
                provider = Provider([ModelResponse('bad')]*3); backend = Backend()
                result = run(HarnessConfig(output_contract=contract), provider, backend, Path(td)/'episode')
                self.assertEqual(result['status'], 'scored'); self.assertEqual(result['score'], 0)
                self.assertEqual(result['score_source'], 'format_retry_exhausted'); self.assertEqual(result['decisions'], 1)
                self.assertEqual(result['protocol_errors'], 3); self.assertEqual(len(provider.inputs), 3)
                self.assertFalse(backend.calls); self.assertEqual(backend.grades, 0); self.assertTrue(backend.closed)
                self.assertFalse((Path(td)/'episode/grader_response.json').exists())

    def test_provider_failure_during_format_retry_stays_unscored(self):
        provider = Provider([ModelResponse('bad'), ProviderError('transport failure', [{'attempt': 3}])]); backend = Backend()
        with tempfile.TemporaryDirectory() as td:
            result = run(HarnessConfig(), provider, backend, Path(td)/'episode')
            self.assertTrue((Path(td)/'episode/decision_001/format_attempt_02/provider_error.json').exists())
        self.assertEqual(result['status'], 'provider_error'); self.assertIsNone(result['score'])
        self.assertEqual(result['protocol_errors'], 1); self.assertEqual(backend.grades, 0)
        self.assertEqual(len(provider.inputs), 2); self.assertTrue(backend.closed)

    def test_invalid_later_action_prevents_all_execution(self):
        for contract in ('text_json', 'xml_tool_call', 'native_tool_calls'):
            with self.subTest(contract=contract), tempfile.TemporaryDirectory() as td:
                bad = response([ToolCall('click', {'x': 10, 'y': 20}), ToolCall('click', {'x': 9999, 'y': 20})], contract)
                backend = Backend(); provider = Provider([bad]*3)
                result = run(HarnessConfig(contract, 'primitive'), provider, backend, Path(td)/'episode')
                self.assertEqual(result['score'], 0); self.assertFalse(backend.calls)


class Sequences(unittest.TestCase):
    def test_all_126_configurations_parse_and_compile_sequences(self):
        for config in matrix()+matrix('legacy_contracts84'):
            group = ToolGroup(config.tool_set); call = group.example(); value = response([call, call], config.output_contract)
            if config.output_contract == 'text_json': value.content = 'Plan:\n```json\n'+value.content+'\n```'
            parsed = decode_calls(value.content, config.output_contract, group.tools, value.tool_calls)
            plans = group.compile_calls(parsed, *config.size)
            self.assertEqual([c.arguments for c in parsed], [call.arguments, call.arguments]); self.assertEqual(len(plans), 2)
            for plan in plans: compile(plan.script, '<synthetic fixture>', 'exec')

    def test_native_requests_allow_multiple_calls(self):
        tools = ToolGroup('primitive').native_tools(); provider = ChatCompletionProvider('fixture', 'https://fixture.invalid')
        self.assertTrue(provider.payload([], tools)['parallel_tool_calls']); self.assertNotIn('parallel_tool_calls', provider.payload([]))

    def test_sequence_order_and_complete_native_history(self):
        calls = [ToolCall('click', {'x': 20, 'y': 30}), ToolCall('type_text', {'text': 'ordered text'})]
        for contract in ('text_json', 'xml_tool_call', 'native_tool_calls'):
            with self.subTest(contract=contract), tempfile.TemporaryDirectory() as td:
                backend = Backend(); provider = Provider([response(calls, contract), response([ToolCall('finish', {'status': 'done'})], contract)])
                result = run(HarnessConfig(contract, 'primitive', 1, 'recent_k', max_decisions=2), provider, backend, Path(td)/'episode')
                self.assertEqual(result['score'], .75); self.assertEqual(result['tool_call_count'], 3)
                self.assertIn('click(20, 30', backend.calls[0].script); self.assertIn('ordered text', backend.calls[1].script)
                self.assertEqual(backend.calls[2].terminal, 'DONE'); self.assertEqual(result['decisions'], 2)
                self.assertEqual(len(json.loads((Path(td)/'episode/decision_001/calls.json').read_text())), 2)
                messages = provider.inputs[1]['messages']
                if contract == 'native_tool_calls':
                    replies = [m for m in messages if m['role'] == 'tool']
                    self.assertEqual([m['tool_call_id'] for m in replies], ['call_0', 'call_1']); self.assertEqual([m['content'] for m in replies], ['', ''])
                    assistant = next(m for m in messages if m['role'] == 'assistant')
                    self.assertTrue(all('index' not in c for c in assistant['tool_calls']))
                else: self.assertIn('ordered text', json.dumps(messages))

    def test_partial_execution_failure_stops_without_replay(self):
        calls = [ToolCall('click', {'x': i, 'y': 20}) for i in (10, 30, 50)]
        backend = Backend(fail_at=2); provider = Provider([response(calls, 'text_json')])
        with tempfile.TemporaryDirectory() as td:
            result = run(HarnessConfig('text_json', tool_set='primitive'), provider, backend, Path(td)/'episode')
            receipt = json.loads((Path(td)/'episode/decision_001/receipt.json').read_text())
            self.assertEqual(receipt['attempted_calls'], 2); self.assertEqual(receipt['planned_calls'], 3)
            self.assertEqual(receipt['actions'][1]['execution_detail']['error_type'], 'ReadTimeout')
            self.assertFalse((Path(td)/'episode/decision_001/action_003').exists())
        self.assertEqual(result['status'], 'environment_error'); self.assertIsNone(result['score']); self.assertIsNone(result['primitive_count'])
        self.assertEqual(len(backend.calls), 2); self.assertEqual(len(provider.inputs), 1); self.assertEqual(backend.grades, 0)

    def test_completion_must_be_last(self):
        group = ToolGroup('primitive')
        with self.assertRaises(ProtocolError): group.compile_calls([ToolCall('finish', {'status': 'done'}), group.example()], 1920, 1080)
        self.assertEqual(group.compile_calls([group.example(), ToolCall('finish', {'status': 'done'})], 1920, 1080)[-1].terminal, 'DONE')

    def test_ambiguous_or_malformed_sequences_rejected_whole(self):
        group = ToolGroup('primitive'); raw = encode(group.example(), 'text_json')
        for text in ('[]', '[[]]', '['+raw+',42]', '['+raw+',]', raw+'\n[]',
                     '{"calls":['+raw+']}', '<tool_call>['+raw+']</tool_call>'):
            with self.subTest(text=text), self.assertRaises(ProtocolError): decode_calls(text, 'text_json', group.tools)
        xml = encode(group.example(), 'xml_tool_call')
        self.assertEqual(len(decode_calls(xml+'\nIntervening explanation\n'+xml, 'xml_tool_call', group.tools)), 2)
        native = response([group.example(), group.example()], 'native_tool_calls').tool_calls; native[1]['id'] = native[0]['id']
        with self.assertRaises(ProtocolError): decode_calls('', 'native_tool_calls', group.tools, native)

    def test_templates_match_actual_contracts(self):
        source = Path(__file__).resolve().parents[1]
        for name, contract in [('json', 'text_json'), ('xml', 'xml_tool_call')]:
            text = (source/f'harness2/prompts/{name}.txt').read_text()
            self.assertIn(COMMON, text); self.assertIn(CONTRACTS[contract], text)
            self.assertIn(CONTRACTS[contract], render_prompt(contract, ToolGroup('primitive')))


class EnvironmentRetries(unittest.TestCase):
    def backend(self): return RemoteOSWorldBackend('http://fixture', setup_wait_seconds=0, grade_wait_seconds=0)

    def test_allocation_timeout_waits_and_retries_with_traceable_lease(self):
        backend = self.backend(); requests = []; creates = []; sleeps = []
        def post(path, body):
            requests.append(path)
            if path == '/server/create':
                creates.append(body)
                if len(creates) == 1: raise EnvironmentError('read timeout', path, {'error_type': 'ReadTimeout'})
                data = {'service_id': 'owned'}
            else: data = {'code': 0}
            return SimpleNamespace(json=lambda: data, content=png())
        backend._post = post
        with patch('harness2.backend.time.sleep', side_effect=sleeps.append): backend.reset({})
        self.assertEqual(sleeps, [10, 0]); self.assertEqual(len(creates), 2)
        self.assertNotEqual(creates[0]['job_id'], creates[1]['job_id']); self.assertEqual([c['lease_ttl_seconds'] for c in creates], [600, 600])
        self.assertIn('/leases/owned/heartbeat', requests); self.assertEqual(backend.setup_attempts[0]['allocation_outcome'], 'unknown')
        backend.close(); self.assertEqual(requests[-1], '/leases/owned/release')

    def test_init_failure_releases_owned_session_before_recreate(self):
        backend = self.backend(); calls = []; n = 0
        def post(path, body):
            nonlocal n
            calls.append(path)
            if path == '/server/create': n += 1; data = {'service_id': f'owned{n}'}
            elif path == '/server/init_env/owned1': data = {'code': 1}
            else: data = {'code': 0}
            return SimpleNamespace(json=lambda: data, content=png())
        backend._post = post
        with patch('harness2.backend.time.sleep'): backend.reset({})
        self.assertLess(calls.index('/leases/owned1/release'), calls.index('/server/create', 1))
        self.assertEqual(backend.service_id, 'owned2'); backend.close()

    def test_failed_cleanup_blocks_further_allocations(self):
        backend = self.backend(); calls = []
        def post(path, body):
            calls.append(path)
            if path.endswith('/release'): raise EnvironmentError('release unavailable')
            data = {'service_id': 'owned'} if path == '/server/create' else {'code': 1 if '/init_env/' in path else 0}
            return SimpleNamespace(json=lambda: data)
        backend._post = post
        with patch('harness2.backend.time.sleep'), self.assertRaises(EnvironmentError): backend.reset({})
        self.assertEqual(calls.count('/server/create'), 1); self.assertEqual(backend.service_id, 'owned')
        self.assertEqual(backend.setup_attempts[0]['cleanup'], 'release_unconfirmed'); backend.client.close()

    def test_three_create_failures_remain_unscored(self):
        backend = self.backend(); backend._post = lambda *args: (_ for _ in ()).throw(EnvironmentError('unavailable'))
        provider = Provider([])
        with tempfile.TemporaryDirectory() as td, patch('harness2.backend.time.sleep') as sleep:
            result = run(HarnessConfig(), provider, backend, Path(td)/'episode')
            state = json.loads((Path(td)/'episode/environment_session.json').read_text())
        self.assertEqual(result['status'], 'environment_error'); self.assertIsNone(result['score'])
        self.assertEqual(len(state['setup_attempts']), 3); self.assertEqual([c.args[0] for c in sleep.call_args_list], [10, 30]); self.assertFalse(provider.inputs)

    def test_executor_errors_detected_without_replay(self):
        for envelope in ({'data': {}}, {'code': 1, 'data': {}}, {'code': 0, 'data': {'info': {'error': 'failed'}}},
                         {'code': 0, 'data': {'returncode': 1}}, {'code': 0, 'data': {'status': 'failed'}}):
            with self.subTest(envelope=envelope):
                backend = self.backend(); backend.service_id = 'owned'; backend.heartbeat = lambda: None; paths = []
                def post(path, body): paths.append(path); return SimpleNamespace(json=lambda: envelope)
                backend._post = post
                plan = ToolGroup('primitive').compile(ToolCall('click', {'x': 10, 'y': 20}), 1920, 1080)
                with self.assertRaises(EnvironmentError) as raised: backend.execute(plan)
                self.assertEqual(raised.exception.receipt['execution_response'], envelope); self.assertEqual(len(paths), 1); backend.client.close()

    def test_invalid_screenshot_retains_execution_phase(self):
        backend = self.backend(); backend.service_id = 'owned'; backend.heartbeat = lambda: None
        envelope = {'code': 0, 'data': {'info': {}}}
        backend._post = lambda *args: SimpleNamespace(json=lambda: envelope, content=b'not a PNG')
        plan = ToolGroup('primitive').compile(ToolCall('click', {'x': 10, 'y': 20}), 1920, 1080)
        with patch('harness2.backend.time.sleep'), self.assertRaises(EnvironmentError) as raised: backend.execute(plan)
        self.assertEqual(raised.exception.phase, 'observe_after_execution')
        self.assertTrue(raised.exception.receipt['observation_error']['invalid_screenshot'])
        backend.client.close()

    def test_screenshot_failure_retains_execution_receipt(self):
        backend = self.backend(); backend.service_id = 'owned'; backend.heartbeat = lambda: None
        envelope = {'code': 0, 'data': {'info': {}, 'done': False}}
        backend._post = lambda *args: SimpleNamespace(json=lambda: envelope)
        backend.observe = lambda: (_ for _ in ()).throw(EnvironmentError('image timeout', receipt={'error_type': 'ReadTimeout'}))
        plan = ToolGroup('primitive').compile(ToolCall('click', {'x': 10, 'y': 20}), 1920, 1080)
        with patch('harness2.backend.time.sleep'), self.assertRaises(EnvironmentError) as raised: backend.execute(plan)
        self.assertEqual(raised.exception.phase, 'observe_after_execution')
        self.assertEqual(raised.exception.receipt['execution']['execution_response'], envelope); backend.client.close()


if __name__ == '__main__': unittest.main()
