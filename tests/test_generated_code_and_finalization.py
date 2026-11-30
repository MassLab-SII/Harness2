"""Known synthetic GUI programs and finalization faults; no external services."""
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from harness2.backend import EnvironmentError, RemoteOSWorldBackend
from harness2.config import HarnessConfig
from harness2.protocol import ProtocolError, ToolCall, decode_response, encode
from harness2.provider import ModelResponse
from harness2.runner import run_episode, write_diagnostic_json
from harness2.tools import ToolGroup
from test_benchmark import png


class GeneratedCode(unittest.TestCase):
    def test_future_imports_preserve_compilation_and_actual_coordinate_mapping(self):
        # These programs are authored test fixtures. Only a fake GUI module is
        # available; no model-supplied code or real desktop code is executed.
        programs = (
            'pyautogui.click(120, 80)',
            'from __future__ import annotations\npoint: MissingType = (120, 80)\npyautogui.click(*point)',
            '"""Synthetic GUI program."""\nfrom __future__ import annotations\npyautogui.click(120, 80)',
        )
        for contract in ('text_json', 'xml_tool_call', 'native_tool_calls'):
            for size in ((1920, 1080), (1280, 720)):
                for code in programs:
                    with self.subTest(contract=contract, size=size, code=code):
                        group = ToolGroup('code_as_action', size)
                        original = ToolCall('execute_pyautogui_code', {'code': code})
                        encoded = encode(original, contract)
                        response = decode_response('' if contract == 'native_tool_calls' else encoded,
                            contract, group.tools, [encoded] if contract == 'native_tool_calls' else None)
                        self.assertEqual(response.calls[0].arguments['code'], code)
                        plan = group.compile_calls(response.calls, *size)[0]
                        compiled = compile(plan.script, '<synthetic generated fixture>', 'exec')
                        calls = []
                        gui = ModuleType('pyautogui')
                        def click(x=None, y=None): calls.append((x, y))
                        gui.click = click
                        namespace = {}
                        with patch.dict(sys.modules, {'pyautogui': gui}):
                            exec(compiled, namespace)
                        expected = (120, 80) if size == (1920, 1080) else (180, 120)
                        self.assertEqual(calls, [expected])
                        self.assertIsNone(plan.primitive_count)
                        self.assertEqual(plan.static_gui_call_count, 1)
                        self.assertEqual(plan.action_categories, ('click',))
                        if 'MissingType' in code:
                            self.assertEqual(namespace['__annotations__']['point'], 'MissingType')

    def test_invalid_model_source_remains_a_format_error(self):
        group = ToolGroup('code_as_action', (1280, 720))
        for code in ('return 1', 'pyautogui.click(1, 2)\nfrom __future__ import annotations'):
            with self.subTest(code=code), self.assertRaises(ProtocolError):
                group.compile(ToolCall('execute_pyautogui_code', {'code': code}), 1280, 720)


class Provider:
    def __init__(self, content='Task completed.'):
        self.content = content
        self.requests = 0
    def payload(self, messages, tools=None): return {'messages': messages}
    def complete(self, messages, tools=None):
        self.requests += 1
        return ModelResponse(content=self.content)


class Backend:
    def __init__(self, score=.75, detail=None, cleanup_error=None):
        self.score = score
        self.last_evaluation = detail if detail is not None else {'score': score}
        self.cleanup_error = cleanup_error
        self.grades = 0
        self.closed = 0
    def reset(self, task): return png()
    def evaluate(self):
        self.grades += 1
        return self.score
    def close(self):
        self.closed += 1
        if self.cleanup_error: raise self.cleanup_error


class Finalization(unittest.TestCase):
    def run_case(self, backend, provider=None):
        provider = provider or Provider()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'episode'
            result = run_episode(HarnessConfig(image_count=1),
                {'id': 'synthetic', 'instruction': 'Synthetic only.'}, provider, backend, output)
            records = {str(path.relative_to(output)): path.read_text()
                for path in output.rglob('*') if path.is_file() and path.suffix in ('.json', '.txt')}
        self.assertEqual(json.loads(records['result.json']), result)
        return result, records

    def test_normal_grade_and_close_preserve_unwrapped_diagnostics(self):
        backend = Backend()
        result, records = self.run_case(backend)
        self.assertEqual((result['status'], result['score'], result['score_source']), ('scored', .75, 'osworld_grader'))
        self.assertEqual(json.loads(records['grader_response.json']), {'score': .75})
        self.assertNotIn('cleanup_error.json', records)
        self.assertEqual((backend.grades, backend.closed), (1, 1))

    def test_invalid_grader_values_keep_grader_error_and_readable_evidence(self):
        for score in (float('nan'), float('inf'), float('-inf')):
            with self.subTest(score=repr(score)):
                backend = Backend(score)
                result, records = self.run_case(backend)
                self.assertEqual(result['status'], 'grader_error')
                self.assertIsNone(result['score'])
                self.assertIsNone(result['score_source'])
                self.assertNotIn('setup_or_runtime_error', [e['kind'] for e in result['events']])
                diagnostic = json.loads(records['grader_response.json'])
                self.assertEqual(diagnostic['representation_format'], 'python_repr_not_raw_http')
                self.assertIn(repr(score), records[diagnostic['representation_file']])
                self.assertEqual(backend.closed, 1)

    def test_valid_score_is_not_replaced_by_bad_extra_grader_metadata(self):
        backend = Backend(.75, {'score': .75, 'extra': float('nan')})
        result, records = self.run_case(backend)
        self.assertEqual((result['status'], result['score'], result['score_source']), ('scored', .75, 'osworld_grader'))
        self.assertIn('nan', records['grader_response.unserializable.txt'])
        self.assertEqual(backend.closed, 1)

    def test_remote_close_saves_manager_failure_and_owned_session(self):
        backend = RemoteOSWorldBackend('http://synthetic.invalid', pause_seconds=0,
            setup_wait_seconds=0, grade_wait_seconds=0)
        backend.service_id = 'synthetic_owned'
        def reset(task):
            # Real reset renews the lease before returning the first screenshot.
            import time; backend.last_renewal = time.monotonic()
            backend._record('ready')
            return png()
        backend.reset = reset
        backend.evaluate = lambda: .75
        reply = {'error': 'synthetic manager release failure'}
        with patch.object(backend, '_json', return_value=reply) as request, \
             patch.object(backend.client, 'post', side_effect=AssertionError('network forbidden')), \
             patch.object(backend.client, 'close') as closed:
            result, records = self.run_case(backend)
        self.assertEqual((result['status'], result['score']), ('scored', .75))
        diagnostic = json.loads(records['cleanup_error.json'])
        self.assertEqual(diagnostic['execution_detail'], reply)
        self.assertEqual(diagnostic['service_id'], 'synthetic_owned')
        session = json.loads(records['environment_session.json'])
        self.assertEqual((session['status'], session['service_id']), ('cleanup_failed', 'synthetic_owned'))
        request.assert_called_once_with('/leases/synthetic_owned/release', {})
        closed.assert_called_once_with()
        self.assertEqual(result['events'][-1]['kind'], 'cleanup_error')

    def test_cleanup_nonfinite_reply_does_not_destroy_result(self):
        error = EnvironmentError('synthetic cleanup failed', 'release', {'code': 1, 'extra': float('nan')})
        backend = Backend(cleanup_error=error)
        result, records = self.run_case(backend)
        self.assertEqual((result['status'], result['score']), ('scored', .75))
        self.assertEqual(result['events'][-1]['kind'], 'cleanup_error')
        self.assertIn('nan', records['cleanup_error.unserializable.txt'])
        self.assertIn('diagnostic_serialization_error', json.loads(records['cleanup_error.json']))

    def test_format_zero_remains_tagged_zero_when_cleanup_fails(self):
        backend = Backend(cleanup_error=EnvironmentError('synthetic cleanup failed', 'release', {'code': 1}))
        provider = Provider('Missing action.')
        result, records = self.run_case(backend, provider)
        self.assertEqual((result['status'], result['score'], result['score_source']), ('scored', 0, 'format_retry_exhausted'))
        self.assertEqual((provider.requests, backend.grades, backend.closed), (3, 0, 1))
        self.assertIn('cleanup_error.json', records)

    def test_diagnostic_fallback_does_not_hide_storage_failure(self):
        with patch('harness2.runner.write_json', side_effect=PermissionError('synthetic permission error')):
            with self.assertRaises(PermissionError):
                write_diagnostic_json('unused.json', {'score': 1})


if __name__ == '__main__':
    unittest.main()
