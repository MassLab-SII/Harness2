"""Malformed service bodies remain attributable and byte-exact in local logs."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from harness2.config import HarnessConfig
from harness2.provider import ChatCompletionProvider, ProviderError
from test_retry_sequences import Backend, run


class HTTPReply:
    status = 200

    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, limit):
        return self.body[:limit]


def body(message, usage=None):
    value = {'model': 'synthetic', 'choices': [{'message': message, 'finish_reason': 'stop'}]}
    if usage is not None:
        value['usage'] = usage
    return json.dumps(value, ensure_ascii=False, indent=2).encode('utf-8')


class ProviderRecording(unittest.TestCase):
    def provider(self):
        return ChatCompletionProvider('synthetic', 'https://synthetic.invalid',
            key_env='AUDIT_SYNTHETIC_KEY', retries=0)

    def assert_bad_body_is_recorded(self, raw):
        with patch.dict(os.environ, {'AUDIT_SYNTHETIC_KEY': 'synthetic'}), \
                patch('harness2.provider.urllib.request.urlopen', return_value=HTTPReply(raw)) as request:
            with self.assertRaises(ProviderError) as caught:
                self.provider().complete([])
            self.assertEqual(caught.exception.raw_response_bytes, raw)
            self.assertEqual(request.call_count, 1)
            self.assertEqual(caught.exception.transport_attempts[-1]['http_status'], 200)

        backend = Backend()
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {'AUDIT_SYNTHETIC_KEY': 'synthetic'}), \
                patch('harness2.provider.urllib.request.urlopen', return_value=HTTPReply(raw)) as request:
            output = Path(temp) / 'episode'
            result = run(HarnessConfig(tool_set='primitive', image_count=1, max_decisions=2),
                self.provider(), backend, output)
            attempt = output / 'decision_001/format_attempt_01'
            self.assertEqual((attempt / 'provider_response.raw').read_bytes(), raw)
            self.assertTrue((attempt / 'provider_error.json').is_file())
            self.assertFalse((attempt / 'response.json').exists())
            self.assertFalse((output / 'decision_002').exists())
            self.assertEqual(json.loads((output / 'result.json').read_text())['status'], 'provider_error')
            self.assertEqual(request.call_count, 1)
        self.assertEqual(result['status'], 'provider_error')
        self.assertIsNone(result['score'])
        self.assertIsNone(result['score_source'])
        self.assertEqual(result['protocol_errors'], 0)
        self.assertEqual(result['model_requests'], 1)
        self.assertEqual(result['tool_call_count'], 0)
        self.assertEqual(backend.calls, [])
        self.assertEqual(backend.grades, 0)
        self.assertTrue(backend.closed)
        self.assertEqual([event['kind'] for event in result['events']], ['provider_error'])

    def test_nonfinite_usage_is_provider_error_with_original_bytes(self):
        # 1e309 is a JSON numeric literal that becomes float('inf') in Python.
        raw = (b'{ "choices": [{"message":{"content":"Task completed."}}],\n'
               b'  "usage": {"total_tokens": 1e309} }\n')
        self.assert_bad_body_is_recorded(raw)

    def test_deep_unknown_metadata_is_provider_error_with_original_bytes(self):
        # The lower depth reproduces the persistence failure; a much deeper
        # body also exercises parsers whose recursion limit is reached first.
        for depth in (1100, 10000):
            raw = (b'{"choices":[{"message":{"content":"Task completed."}}],"extra":'
                   + b'[' * depth + b'0' + b']' * depth + b'}')
            with self.subTest(depth=depth):
                self.assert_bad_body_is_recorded(raw)

    def test_each_reasoning_field_is_checked_even_when_other_is_selected(self):
        for reasoning_content, reasoning in (
                ('selected valid trace', {'opaque': 'invalid string field'}),
                ([], 'selected valid trace')):
            raw = body({'role': 'assistant', 'content': 'Task completed.',
                'reasoning_content': reasoning_content, 'reasoning': reasoning})
            with self.subTest(reasoning_content_type=type(reasoning_content).__name__):
                self.assert_bad_body_is_recorded(raw)

    def test_normal_native_response_history_and_grading_are_preserved(self):
        arguments = '{ "x": 12, "y": 34 }'
        first_message = {'role': 'assistant', 'content': 'Click the button.',
            'reasoning_content': 'primary trace', 'reasoning': 'secondary trace',
            'tool_calls': [{'id': 'call_fixture', 'type': 'function', 'index': 0,
                'function': {'name': 'click', 'arguments': arguments}}]}
        first = body(first_message, {'total_tokens': 7, 'prompt_tokens_details': {'cached_tokens': 2}})
        last = body({'role': 'assistant', 'content': 'Task completed.', 'reasoning_content': None},
            {'total_tokens': 3})
        replies = iter((first, last))
        requests = []

        def respond(request, timeout):
            requests.append(json.loads(request.data))
            return HTTPReply(next(replies))

        backend = Backend()
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {'AUDIT_SYNTHETIC_KEY': 'synthetic'}), \
                patch('harness2.provider.urllib.request.urlopen', side_effect=respond):
            output = Path(temp) / 'episode'
            result = run(HarnessConfig('native_tool_calls', 'primitive', 1, 'full', max_decisions=2),
                self.provider(), backend, output)
            saved = json.loads((output / 'decision_001/format_attempt_01/response.json').read_text())
            self.assertEqual(saved['raw_response'], json.loads(first))
            self.assertEqual(saved['assistant_message'], first_message)
            self.assertFalse((output / 'decision_001/format_attempt_01/provider_response.raw').exists())
        self.assertEqual((result['status'], result['score_source'], result['score']), ('scored', 'osworld_grader', .75))
        self.assertEqual(result['usage']['total_tokens'], 10)
        self.assertEqual((len(backend.calls), backend.grades, len(requests)), (1, 1, 2))
        self.assertTrue(backend.closed)
        assistant = next(message for message in requests[1]['messages'] if message['role'] == 'assistant')
        self.assertEqual(assistant['content'], first_message['content'])
        self.assertEqual(assistant['reasoning_content'], 'primary trace')
        self.assertEqual(assistant['reasoning'], 'secondary trace')
        self.assertEqual(assistant['tool_calls'][0]['function']['arguments'], arguments)
        self.assertEqual(assistant['tool_calls'][0]['id'], 'call_fixture')
        self.assertNotIn('index', assistant['tool_calls'][0])
        tool = next(message for message in requests[1]['messages'] if message['role'] == 'tool')
        self.assertEqual((tool['tool_call_id'], tool['content']), ('call_fixture', ''))

    def test_provider_error_during_format_retry_remains_unscored(self):
        invalid_format = body({'role': 'assistant', 'content': 'No action supplied.'})
        invalid_provider = (b'{"choices":[{"message":{"content":"Task completed."}}],'
                            b'"usage":{"total_tokens":1e309}}')
        replies = iter((invalid_format, invalid_provider))
        requests = []

        def respond(request, timeout):
            requests.append(request.data)
            return HTTPReply(next(replies))

        backend = Backend()
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {'AUDIT_SYNTHETIC_KEY': 'synthetic'}), \
                patch('harness2.provider.urllib.request.urlopen', side_effect=respond):
            output = Path(temp) / 'episode'
            result = run(HarnessConfig(tool_set='primitive', image_count=1), self.provider(), backend, output)
            self.assertEqual((output / 'decision_001/format_attempt_02/provider_response.raw').read_bytes(), invalid_provider)
            self.assertTrue((output / 'decision_001/format_attempt_01/response.json').is_file())
            self.assertFalse((output / 'decision_001/format_attempt_03').exists())
        self.assertEqual(requests[0], requests[1])
        self.assertEqual((result['status'], result['protocol_errors'], result['model_requests']), ('provider_error', 1, 2))
        self.assertIsNone(result['score'])
        self.assertIsNone(result['score_source'])
        self.assertEqual((len(backend.calls), backend.grades), (0, 0))
        self.assertTrue(backend.closed)


if __name__ == '__main__':
    unittest.main()
