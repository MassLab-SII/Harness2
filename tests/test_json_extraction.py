import json
import unittest

from harness2.config import matrix
from harness2.protocol import decode, decode_calls, encode, ProtocolError, ToolCall
from harness2.prompt import render_prompt
from harness2.tools import ToolGroup


class JsonExtraction(unittest.TestCase):
    def setUp(self):
        self.group = ToolGroup('primitive')
        self.call = ToolCall('click', {'x': 100, 'y': 200})
        self.raw = encode(self.call, 'text_json')

    def parse(self, text):
        call = decode(text, 'text_json', self.group.tools)
        self.group.compile(call, 1920, 1080)
        return call

    def test_prose_and_markdown_preserve_arguments(self):
        for text in (self.raw, 'I will click.\n' + self.raw,
                     self.raw + '\nThen inspect the screenshot.',
                     'Explanation:\n```json\n' + self.raw + '\n```\nEnd.',
                     '```javascript\n' + self.raw + '\n```',
                     '```\n' + self.raw + '\n```',
                     'Click at [100, 200].\n' + self.raw):
            with self.subTest(text=text):
                self.assertEqual(self.parse(text).arguments, self.call.arguments)

    def test_quoted_braces_nested_values_and_code_are_preserved(self):
        content = 'literal { } [ ] and escaped quote " and slash \\; ' + self.raw
        raw = json.dumps({'tool': 'type_text', 'arguments': {'text': content}, 'reasoning': 'a {brace}'})
        self.assertEqual(self.parse('Type this:\n' + raw + '\nDone.').arguments['text'], content)
        code = 'import pyautogui\nvalue = {"label": "{brace}"}\npyautogui.click(100, 200)'
        raw = json.dumps({'tool': 'execute_pyautogui_code', 'arguments': {'code': code}})
        group = ToolGroup('code_as_action')
        call = decode('Run GUI code:\n```json\n' + raw + '\n```', 'text_json', group.tools)
        self.assertEqual(call.arguments['code'], code)
        self.assertTrue(group.compile(call, 1280, 720).model_code)

    def test_multiple_objects_and_arrays_preserve_all_calls_in_order(self):
        second = encode(ToolCall('type_text', {'text': 'next'}), 'text_json')
        for text in (self.raw + '\nThen type:\n' + second,
                     '[' + self.raw + ']\n[' + second + ']',
                     '```json\n' + self.raw + '\n```\n```javascript\n' + second + '\n```'):
            calls = decode_calls(text, 'text_json', self.group.tools)
            self.assertEqual([c.tool for c in calls], ['click', 'type_text'])
            self.assertEqual(calls[0].arguments, self.call.arguments)
            self.assertEqual(calls[1].arguments, {'text': 'next'})
        with self.assertRaises(ProtocolError):
            self.parse('Example: {}\nActual: ' + self.raw)

    def test_nested_call_is_not_extracted_from_nested_array_or_wrapper(self):
        for text in ('[[' + self.raw + ']]', 'Call list: [[' + self.raw + ']]',
                     '{"wrapper":' + self.raw + '}', 'Wrapper: {"wrapper":' + self.raw + '}'):
            with self.subTest(text=text), self.assertRaises(ProtocolError):
                self.parse(text)

    def test_malformed_objects_are_not_repaired_or_replaced_by_children(self):
        for text in ('Here: ' + self.raw[:-1], 'Here: {"wrapper":' + self.raw,
                     'Here: ' + self.raw[:-1] + ',}', 'Here: ' + self.raw + '\nAnother: {',
                     'Here: {"tool":"click","tool":"click","arguments":{"x":1,"y":2}}',
                     'Here: {"tool":"click","arguments":{"x":NaN,"y":2}}',
                     'Here: {"tool":"click","arguments":{"x":1,"y":2]}'):
            with self.subTest(text=text), self.assertRaises(ProtocolError):
                self.parse(text)

    def test_unknown_tools_fields_and_argument_types_stay_invalid(self):
        for obj in ({'tool': 'not_a_tool', 'arguments': {}},
                    {'tool': 'click', 'arguments': {'x': '100', 'y': 200}},
                    {'tool': 'click', 'arguments': {'x': 100, 'y': 200, 'extra': 1}},
                    {'tool': 'click', 'arguments': {'x': 100, 'y': 200}, 'extra': 1}):
            with self.subTest(obj=obj), self.assertRaises(ProtocolError):
                self.parse('Explanation: ' + json.dumps(obj))

    def test_other_contracts_do_not_gain_json_extraction(self):
        native = encode(self.call, 'native_tool_calls')
        with self.assertRaises(ProtocolError):
            decode('Explanation: ' + self.raw, 'text_json', self.group.tools, [native])
        native['function']['arguments'] = 'Explanation: ' + native['function']['arguments']
        with self.assertRaises(ProtocolError):
            decode('', 'native_tool_calls', self.group.tools, [native])
        with self.assertRaises(ProtocolError):
            decode('Explanation: ' + self.raw, 'xml_tool_call', self.group.tools)
        for text in ('<tool_call>' + self.raw + '</tool_call>',
                     'call("click", x=100, y=200)'):
            with self.subTest(text=text), self.assertRaises(ProtocolError):
                self.parse(text)
        xml = encode(self.call, 'xml_tool_call')
        self.assertEqual(decode('Explanation:\n' + xml, 'xml_tool_call', self.group.tools).arguments, self.call.arguments)

    def test_every_text_json_configuration_accepts_the_declared_wrapping(self):
        checked = 0
        for config in matrix('legacy_contracts84'):
            if config.output_contract != 'text_json':
                continue
            group = ToolGroup(config.tool_set)
            example = group.example()
            response = 'Next action:\n```json\n' + encode(example, 'text_json') + '\n```'
            call = decode(response, 'text_json', group.tools)
            self.assertEqual(call.arguments, example.arguments)
            self.assertTrue(group.compile(call, *config.size).script)
            self.assertIn('Surrounding explanation', render_prompt('text_json', group))
            checked += 1
        self.assertEqual(checked, 42)


if __name__ == '__main__':
    unittest.main()
