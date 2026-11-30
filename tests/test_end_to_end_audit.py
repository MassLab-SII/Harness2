"""Fault branches and cross-component episodes; every provider/desktop is fake."""
import copy
import http.client
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness2.backend import RemoteOSWorldBackend, OSWorldBackend, EnvironmentError
from harness2.completion import completion_declaration
from harness2.config import HarnessConfig, matrix
from harness2.protocol import decode_calls, encode, ToolCall, ProtocolError
from harness2.provider import ChatCompletionProvider, ProviderError, ModelResponse
from harness2.report import aggregate
from harness2.tools import ToolGroup
from test_benchmark import png
from test_retry_sequences import Backend, Provider, response, run


class FullEpisodeComposition(unittest.TestCase):
    def test_all_126_configs_retry_then_sequence_then_completion(self):
        for config in matrix(max_decisions=2, pause_seconds=0):
            with self.subTest(harness=config.id), tempfile.TemporaryDirectory() as temp:
                group = ToolGroup(config.tool_set, config.size)
                action = group.example()
                good = response([action, action], config.output_contract)
                bad = ModelResponse('BAD_ATTEMPT_MUST_NOT_ENTER_HISTORY')
                provider = Provider([bad, bad, good, ModelResponse('Task completed.')])
                backend = Backend()
                result = run(config, provider, backend, Path(temp) / 'episode')
                self.assertEqual((result['status'], result['score_source'], result['score']), ('scored', 'osworld_grader', .75))
                self.assertEqual((len(backend.calls), backend.grades, len(provider.inputs)), (2, 1, 4))
                self.assertEqual(provider.inputs[0], provider.inputs[1])
                self.assertEqual(provider.inputs[1], provider.inputs[2])
                self.assertNotIn('BAD_ATTEMPT', json.dumps(provider.inputs[3]))
                self.assertEqual(result['terminal'], 'completion_declaration')
                self.assertEqual(result['protocol_errors'], 2)
                self.assertTrue(backend.closed)
                for payload in provider.inputs:
                    blocks = payload['messages'][-1]['content']
                    # The current screenshot is last. The only text allowed in
                    # that message is the task (+ Previous operations) when no
                    # retained decision messages precede it.
                    self.assertEqual(blocks[-1]['type'], 'image_url')
                    self.assertTrue(all(block['type'] == 'image_url' for block in blocks[1:]))
                    if blocks[0]['type'] == 'text':
                        self.assertEqual(len(payload['messages']), 2)
                    self.assertNotIn('Decision ', json.dumps(payload['messages'][1:]))

    def test_invalid_last_call_prevents_every_action_in_each_tool_format(self):
        for tools in ('unified_schema', 'code_as_action', 'primitive'):
            for contract in ('text_json', 'xml_tool_call', 'native_tool_calls'):
                with self.subTest(tools=tools, contract=contract), tempfile.TemporaryDirectory() as temp:
                    group = ToolGroup(tools, (1280, 720))
                    bad = ToolCall(group.example().tool, {})
                    provider = Provider([response([group.example(), bad], contract)] * 3)
                    backend = Backend()
                    result = run(HarnessConfig(contract, tools, resolution='1280x720'), provider, backend, Path(temp) / 'episode')
                    self.assertEqual(result['score_source'], 'format_retry_exhausted')
                    self.assertEqual(result['score'], 0)
                    self.assertEqual(len(provider.inputs), 3)
                    self.assertEqual((len(backend.calls), backend.grades), (0, 0))


class ProseAndCompletion(unittest.TestCase):
    def test_xml_encoding_preserves_carriage_returns_and_framing(self):
        group = ToolGroup('primitive')
        for text in ('\r', 'text\r', '\r\n', '\n\r', 'text\r\n', '\rtext\n', ''):
            call = ToolCall('type_text', {'text': text})
            raw = encode(call, 'xml_tool_call')
            with self.subTest(text=repr(text)):
                self.assertEqual(decode_calls(raw, 'xml_tool_call', group.tools)[0].arguments, call.arguments)

    def test_prose_labels_do_not_hide_or_rewrite_json_actions(self):
        group = ToolGroup('primitive')
        calls = [ToolCall('click', {'x': 10, 'y': 20}), ToolCall('type_text', {'text': '[Save] {value}'})]
        raw = 'Use [File > Save]. ' + encode(calls[0], 'text_json') + '\nChoose {Save}. ' + encode(calls[1], 'text_json')
        parsed = decode_calls(raw, 'text_json', group.tools)
        self.assertEqual([c.arguments for c in parsed], [c.arguments for c in calls])
        for annotation in ('[broken', '[{"tool":"click",]', '{tool:"click"}', '{}', '[]'):
            with self.subTest(annotation=annotation), self.assertRaises(ProtocolError):
                decode_calls(annotation + '\n' + encode(calls[0], 'text_json'), 'text_json', group.tools)

    def test_completion_contradictions_and_examples_are_not_terminal(self):
        for text in ('Task completed. I need to save the file.', 'Task completed. Saving is still pending.',
                     '任务已完成。还需点击保存。', 'For example, Task completed.'):
            with self.subTest(text=text): self.assertIsNone(completion_declaration(text))
        for text in ('Task completed. The file is saved.', 'Task completed. I need to mention that the file is saved.',
                     'Task completed. No work is pending.'):
            with self.subTest(text=text): self.assertIsNotNone(completion_declaration(text))


class CorruptObservations(unittest.TestCase):
    @staticmethod
    def corrupt():
        return b'\x89PNG\r\n\x1a\n' + struct.pack('>I', 13) + b'IHDR' + struct.pack('>II', 1920, 1080)

    def test_bad_initial_image_releases_known_session_and_recreates(self):
        backend = RemoteOSWorldBackend('http://fixture.invalid', setup_wait_seconds=0, grade_wait_seconds=0)
        created = [];released = []
        def request(path, body):
            if path == '/server/create':
                name = f'synthetic_{len(created)}';created.append(name)
                return {'code': 0, 'service_id': name}
            if path.endswith('/release'): released.append(backend.service_id)
            return {'code': 0}
        backend._json = request
        good = png()
        backend._post = lambda *a, **k: SimpleNamespace(content=self.corrupt() if len(created) == 1 else good)
        with patch('harness2.backend.time.sleep') as sleep:
            self.assertEqual(backend.reset({'id': 'synthetic'}), good)
        self.assertEqual((len(created), released), (2, ['synthetic_0']))
        self.assertIn(((10,), {}), [(c.args, c.kwargs) for c in sleep.call_args_list])
        self.assertEqual([r['status'] for r in backend.setup_attempts], ['failed', 'ready'])
        backend.close()

    def test_image_failure_after_action_preserves_receipt_and_does_not_replay(self):
        backend = RemoteOSWorldBackend('http://fixture.invalid', setup_wait_seconds=0, grade_wait_seconds=0)
        backend.service_id = 'synthetic';backend.heartbeat = lambda: None
        executions = []
        def execute(path, body):
            executions.append(body)
            return {'code': 0, 'data': {'info': {}}}
        backend._json = execute
        backend._post = lambda *a, **k: SimpleNamespace(content=self.corrupt())
        plan = ToolGroup('primitive').compile(ToolCall('click', {'x': 10, 'y': 20}), 1920, 1080)
        with patch('harness2.backend.time.sleep'), self.assertRaises(EnvironmentError) as caught:
            backend.execute(plan)
        self.assertEqual(caught.exception.phase, 'observe_after_execution')
        self.assertEqual(len(executions), 1)
        self.assertEqual(caught.exception.receipt['execution']['execution_response']['code'], 0)
        backend.client.close()

    def test_local_reset_retries_invalid_images_and_valid_png_is_accepted(self):
        attempts = []
        image = png()
        def reset(**kwargs):
            attempts.append(1);return {'screenshot': image}
        env = SimpleNamespace(reset=reset, _get_obs=lambda: {'screenshot': self.corrupt() if len(attempts) < 3 else image})
        backend = OSWorldBackend(env, setup_wait_seconds=0)
        with patch('harness2.backend.time.sleep'):
            self.assertEqual(backend.reset({'id': 'synthetic'}), image)
        self.assertEqual(len(attempts), 3)


class ReportIdentity(unittest.TestCase):
    def test_same_scope_compares_and_mixed_scope_rejects(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ids = [HarnessConfig().id, HarnessConfig(tool_set='primitive').id]
            for i, harness in enumerate(ids):
                folder = root / str(i);folder.mkdir()
                manifest = {'task_id': 'task', 'harness_id': harness, 'task_sha256': 'task-sha',
                    'config': HarnessConfig(tool_set='unified_schema' if i == 0 else 'primitive').to_dict(),
                    'provenance': {'model': 'fixture', 'source_manifest_sha256': 'one'}}
                result = {'task_id': 'task', 'harness_id': harness, 'status': 'scored', 'score': i, 'protocol_errors': 0}
                (folder / 'manifest.json').write_text(json.dumps(manifest));(folder / 'result.json').write_text(json.dumps(result))
            report = aggregate(root, ids[0], allow_synthetic=True)
            self.assertEqual(report['paired_comparisons'][0]['common_episodes'], 1)
            self.assertEqual(report['paired_comparisons'][0]['mean_change'], 1)
            manifest['provenance']['provider_parameters'] = {'temperature': .5}
            (root / '1/manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'incompatible provider settings'):
                aggregate(root, ids[0], allow_synthetic=True)
            manifest['provenance']['model'] = 'fixture_b'
            manifest['provenance']['provider_endpoint_sha256'] = 'other-model-endpoint'
            (root / '1/manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(len(aggregate(root, ids[0], allow_synthetic=True)['summaries']), 2)
            manifest['provenance']['source_manifest_sha256'] = 'two'
            (root / '1/manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'incompatible benchmark versions/settings'):
                aggregate(root, ids[0], allow_synthetic=True)


if __name__ == '__main__': unittest.main()
