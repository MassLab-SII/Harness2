"""Synthetic extraction and shared-loop regression checks, without real GUI calls."""
import json
from pathlib import Path
import tempfile
import unittest

from harness2.config import HarnessConfig, matrix
from harness2.protocol import decode_calls, decode_response, encode, ProtocolError, ToolCall
from harness2.provider import ModelResponse
from harness2.tools import ToolGroup
from test_retry_sequences import Backend, Provider, run


def block(call):
    return encode(call, 'xml_tool_call').split('\n', 1)[1]


class XmlExtraction(unittest.TestCase):
    def setUp(self):
        self.group = ToolGroup('primitive')
        self.call = ToolCall('click', {'x': 100, 'y': 200})

    def test_prose_fences_and_optional_action_all_xml_configurations(self):
        checked = 0
        for config in matrix('legacy_contracts84'):
            if config.output_contract != 'xml_tool_call':
                continue
            group = ToolGroup(config.tool_set)
            call = group.example()
            for body in (encode(call, 'xml_tool_call'), block(call)):
                for text in (body, 'I will help.\n' + body + '\nPlease wait.',
                             '说明：\n```xml\n' + body + '\n```\n以上是操作。'):
                    with self.subTest(config=config.id, text=text):
                        parsed = decode_calls(text, 'xml_tool_call', group.tools)
                        self.assertEqual([c.arguments for c in parsed], [call.arguments])
                        self.assertTrue(group.compile_calls(parsed, *config.size)[0].script)
            checked += 1
        self.assertEqual(checked, 42)

    def test_action_metadata_preserved_and_optional(self):
        call = ToolCall('click', {'x': 1, 'y': 2}, final='Click the menu.')
        parsed = decode_calls('Explanation.\n' + encode(call, 'xml_tool_call'), 'xml_tool_call', self.group.tools)
        self.assertEqual(parsed[0].final, call.final)
        self.assertEqual(decode_calls(block(call), 'xml_tool_call', self.group.tools)[0].final, '')

    def test_multiple_blocks_with_interleaved_prose_preserve_order(self):
        calls = [self.call, ToolCall('type_text', {'text': 'hello'}), ToolCall('finish', {'status': 'done'})]
        text = '\nNext operation:\n'.join('```xml\n' + block(c) + '\n```' for c in calls)
        parsed = decode_calls(text, 'xml_tool_call', self.group.tools)
        self.assertEqual([c.tool for c in parsed], [c.tool for c in calls])
        self.assertEqual([c.arguments for c in parsed], [c.arguments for c in calls])
        self.assertEqual(self.group.compile_calls(parsed, 1920, 1080)[-1].terminal, 'DONE')

    def test_parameter_text_not_rewritten(self):
        content = '  <b> & "quotes" &amp;\nAction: this is text\n  '
        call = ToolCall('type_text', {'text': content})
        parsed = decode_calls('Explanation:\n' + block(call), 'xml_tool_call', self.group.tools)
        self.assertEqual(parsed[0].arguments['text'], content)

    def test_no_other_format_fallback(self):
        raw = encode(self.call, 'text_json')
        for text in (raw, 'Explanation: ' + raw, '<tool_call>' + raw + '</tool_call>',
                     '<action tool="click"><x>100</x></action>', 'click(100,200)'):
            with self.subTest(text=text), self.assertRaises(ProtocolError):
                decode_calls(text, 'xml_tool_call', self.group.tools)
        with self.assertRaises(ProtocolError):
            decode_calls(block(self.call), 'xml_tool_call', self.group.tools, [encode(self.call, 'native_tool_calls')])
        with self.assertRaises(ProtocolError):
            decode_calls(block(self.call), 'native_tool_calls', self.group.tools, [])

    def test_broken_sequence_never_drops_a_call(self):
        good = block(self.call)
        for bad in (good + '\n<tool_call><function=click>', '</tool_call>\n' + good,
                    '<tool_call>' + good + '</tool_call>', good + '\n<tool_call',
                    good + '\n<tool_call extra="1"></tool_call>', good.replace('</function>', '')):
            with self.subTest(text=bad), self.assertRaises(ProtocolError):
                decode_calls(bad, 'xml_tool_call', self.group.tools)

    def test_invalid_inner_calls_are_not_skipped(self):
        for invalid in (ToolCall('unknown', {}), ToolCall('click', {'x': '"100"', 'y': 200}),
                        ToolCall('click', {'x': 100, 'y': 200, 'extra': True})):
            with self.subTest(call=invalid), self.assertRaises(ProtocolError):
                parsed = decode_calls(block(self.call) + '\nExplanation:\n' + block(invalid), 'xml_tool_call', self.group.tools)
                self.group.compile_calls(parsed, 1920, 1080)

    def test_completion_prose_with_xml_keeps_the_action(self):
        parsed = decode_response('Task completed.\n' + block(self.call), 'xml_tool_call', self.group.tools)
        self.assertFalse(parsed.completion)
        self.assertEqual(parsed.calls[0].arguments, self.call.arguments)

    def test_shared_loop_executes_extracted_sequence(self):
        finish = ToolCall('finish', {'status': 'done'})
        text = 'I will click.\n```xml\n' + block(self.call) + '\n```\nNow finish.\n' + block(finish)
        provider = Provider([ModelResponse(content=text)])
        backend = Backend()
        with tempfile.TemporaryDirectory() as td:
            result = run(HarnessConfig('xml_tool_call', 'primitive'), provider, backend, Path(td)/'episode')
        self.assertEqual(result['score'], .75)
        self.assertEqual(result['protocol_errors'], 0)
        self.assertEqual(result['tool_call_count'], 2)
        self.assertEqual(backend.calls[-1].terminal, 'DONE')

    def test_shared_loop_validates_whole_sequence_before_execution(self):
        invalid = block(ToolCall('click', {'x': '"100"', 'y': 200}))
        text = block(self.call) + '\nExplanation.\n' + invalid
        provider = Provider([ModelResponse(content=text)] * 3)
        backend = Backend()
        with tempfile.TemporaryDirectory() as td:
            result = run(HarnessConfig('xml_tool_call', 'primitive'), provider, backend, Path(td)/'episode')
        self.assertFalse(backend.calls)
        self.assertEqual(result['score_source'], 'format_retry_exhausted')
        self.assertEqual(provider.inputs[0], provider.inputs[1])
        self.assertEqual(provider.inputs[1], provider.inputs[2])


if __name__ == '__main__':
    unittest.main()
