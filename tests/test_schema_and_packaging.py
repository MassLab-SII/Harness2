"""Synthetic regressions for real schema conflicts and response packaging."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from harness2.config import HarnessConfig
from harness2.protocol import ProtocolError, ToolCall, decode_calls, encode
from harness2.tools import ToolGroup, validate
from test_retry_sequences import Provider, Backend, response, run


class SchemaAndPackaging(unittest.TestCase):
    def test_xml_literal_greater_than_is_preserved_in_text_and_code(self):
        for name, call in [('primitive', ToolCall('type_text', {'text': 'Tools > Preferences'})),
                           ('code_as_action', ToolCall('execute_pyautogui_code', {'code': 'if 3 > 2:\n    pyautogui.click(12,34)'}))]:
            group = ToolGroup(name)
            raw = encode(call, 'xml_tool_call')
            parsed = decode_calls('Explanation\n' + raw, 'xml_tool_call', group.tools)
            self.assertEqual(parsed[0].arguments, call.arguments)
            group.compile_calls(parsed, 1920, 1080)

    def test_xml_values_are_raw_text_as_in_reference_parser(self):
        # No escaping: &, < and entity-looking text are kept exactly as written.
        group = ToolGroup('primitive')
        for value in ('Tom & Jerry', '=IF(A1<5,1,0)', 'literal ]]> ending', 'A &amp; B stays literal', '<b>bold</b>'):
            raw = encode(ToolCall('type_text', {'text': value}), 'xml_tool_call')
            self.assertIn(value, raw)
            self.assertEqual(decode_calls(raw, 'xml_tool_call', group.tools)[0].arguments['text'], value)
        code_group = ToolGroup('code_as_action')
        code = 'for i in range(3):\n    if i < 2 and True & True:\n        pyautogui.press("down")'
        raw = encode(ToolCall('execute_pyautogui_code', {'code': code}), 'xml_tool_call')
        self.assertEqual(decode_calls(raw, 'xml_tool_call', code_group.tools)[0].arguments['code'], code)
        for value in ('a</parameter>b', 'x</function>', '<tool_call>'):
            with self.assertRaises(ProtocolError): encode(ToolCall('type_text', {'text': value}), 'xml_tool_call')

    def test_unified_schema_native_declaration_rejects_the_observed_scroll_coordinate(self):
        group = ToolGroup('unified_schema')
        spec = group.native_tools()[0]['function']['parameters']
        args = {'action': 'scroll', 'pixels': -5, 'coordinate': [628, 600]}
        with self.assertRaisesRegex(ProtocolError, 'unknown: coordinate'):
            validate(args, spec)
        for contract in ('text_json', 'xml_tool_call', 'native_tool_calls'):
            value = response([ToolCall('computer_use', args)], contract)
            with self.subTest(contract=contract), self.assertRaisesRegex(ProtocolError, 'unknown: coordinate'):
                calls = decode_calls(value.content, contract, group.tools, value.tool_calls)
                group.compile_calls(calls, 1280, 720)
        plans = group.compile_calls([ToolCall('computer_use', {'action': 'mouse_move', 'coordinate': [628, 600]}),
                                     ToolCall('computer_use', {'action': 'scroll', 'pixels': -5})], 1280, 720)
        self.assertIn('moveTo(1206, 648)', plans[0].script)
        self.assertIn('scroll(-5)', plans[1].script)

    def test_action_specific_required_fields_are_declared_and_enforced(self):
        for tool_set, name, valid, invalid in [
            ('unified_schema', 'computer_use', {'action': 'key', 'keys': ['enter']}, {'action': 'key'}),
            ('unified_schema', 'computer_use', {'action': 'terminate', 'status': 'success'}, {'action': 'terminate'}),
            ('code_as_action', 'computer', {'action': 'terminate', 'status': 'success'}, {'action': 'terminate'}),
            ('code_as_action', 'computer', {'action': 'wait'}, {'action': 'wait', 'status': 'success'}),
        ]:
            group = ToolGroup(tool_set)
            spec = next(t['function']['parameters'] for t in group.native_tools() if t['function']['name'] == name)
            validate(valid, spec)
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ProtocolError, 'unknown or missing fields'):
                validate(invalid, spec)

    def test_missing_y_and_unsupported_key_are_not_repaired(self):
        group = ToolGroup('primitive')
        with self.assertRaisesRegex(ProtocolError, 'missing: y'):
            group.compile(ToolCall('click', {'x': {'x': 1363, 'y': 391}}), 1920, 1080)
        self.assertIn('win', group.tools['press']['properties']['key']['enum'])
        self.assertNotIn('super', group.tools['press']['properties']['key']['enum'])
        with self.assertRaisesRegex(ProtocolError, 'not a declared value'):
            group.compile(ToolCall('press', {'key': 'super'}), 1920, 1080)

    def test_multi_character_key_names_are_case_insensitive(self):
        # PyAutoGUI lowercases multi-character key names; single characters are exact.
        ind, unified = ToolGroup('primitive'), ToolGroup('unified_schema')
        for call, expected in [(ToolCall('press', {'key': 'Home'}), "press('home')"),
                               (ToolCall('key_down', {'key': 'SHIFT'}), "keyDown('shift')"),
                               (ToolCall('hotkey', {'keys': ['Ctrl', 'F4']}), "hotkey('ctrl', 'f4')")]:
            self.assertIn(expected, ind.compile(call, 1920, 1080).script)
        plan = unified.compile(ToolCall('computer_use', {'action': 'key', 'keys': ['Return']}), 1920, 1080)
        self.assertIn("press('return')", plan.script)
        plan = unified.compile(ToolCall('computer_use', {'action': 'left_click', 'coordinate': [10, 10], 'text': 'Ctrl+Shift'}), 1920, 1080)
        self.assertIn("keyDown('ctrl')", plan.script); self.assertIn("keyUp('shift')", plan.script)
        for key in ('A', 'Super', 'Hom e'):
            with self.subTest(key=key), self.assertRaisesRegex(ProtocolError, 'not a declared value'):
                ind.compile(ToolCall('press', {'key': key}), 1920, 1080)
        with self.assertRaisesRegex(ProtocolError, 'pattern'):
            unified.compile(ToolCall('computer_use', {'action': 'left_click', 'coordinate': [10, 10], 'text': 'Ctrl+A'}), 1920, 1080)

    def test_separate_json_objects_execute_in_order_and_enter_history(self):
        calls = [ToolCall('click', {'x': 12, 'y': 34}), ToolCall('type_text', {'text': 'next'})]
        value = response(calls, 'text_json')
        value.content = '\nThen:\n'.join('```javascript\n' + encode(c, 'text_json') + '\n```' for c in calls)
        value.assistant_message['content'] = value.content
        provider = Provider([value, response([ToolCall('finish', {'status': 'done'})], 'text_json')])
        backend = Backend()
        with tempfile.TemporaryDirectory() as td:
            result = run(HarnessConfig('text_json', 'primitive', max_decisions=2), provider, backend, Path(td)/'episode')
        self.assertEqual(result['tool_call_count'], 3)
        self.assertEqual(result['protocol_errors'], 0)
        self.assertIn('click(12, 34', backend.calls[0].script)
        self.assertIn('next', backend.calls[1].script)
        self.assertIn('next', json.dumps(provider.inputs[1]['messages']))

    def test_separate_json_bad_later_call_executes_nothing(self):
        good = encode(ToolCall('click', {'x': 12, 'y': 34}), 'text_json')
        for bad in ('{"tool":"click","arguments":{"x":1}}', '{"tool":"click",',
                    '{"tool":"unknown","arguments":{}}', '{"tool":"click","arguments":{"x":1,"x":2,"y":3}}'):
            value = response([], 'text_json')
            value.content = good + '\nExplanation\n' + bad
            backend = Backend()
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as td:
                result = run(HarnessConfig('text_json', 'primitive'), Provider([value]*3), backend, Path(td)/'episode')
                self.assertEqual(result['terminal'], 'format_retry_exhausted')
                self.assertFalse(backend.calls)
                self.assertEqual(backend.grades, 0)

    def test_native_prose_and_metadata_do_not_change_calls_or_history(self):
        calls = [ToolCall('click', {'x': 12, 'y': 34}), ToolCall('type_text', {'text': 'next'})]
        value = response(calls, 'native_tool_calls')
        value.content = 'I will click and type.'
        for item in value.tool_calls:
            item['index'] = 17
            item['provider_metadata'] = {'trace': 'synthetic'}
            item['function']['provider_metadata'] = {'trace': 'synthetic'}
        before = copy.deepcopy(value.tool_calls)
        parsed = decode_calls(value.content, 'native_tool_calls', tool_calls=value.tool_calls)
        self.assertEqual([c.arguments for c in parsed], [c.arguments for c in calls])
        self.assertEqual(value.tool_calls, before)
        provider = Provider([value, response([ToolCall('finish', {'status': 'done'})], 'native_tool_calls')])
        with tempfile.TemporaryDirectory() as td:
            result = run(HarnessConfig('native_tool_calls', 'primitive', max_decisions=2), provider, Backend(), Path(td)/'episode')
        self.assertEqual(result['protocol_errors'], 0)
        history = next(m['tool_calls'] for m in provider.inputs[1]['messages'] if m['role'] == 'assistant')
        self.assertEqual([c['id'] for c in history], ['call_0', 'call_1'])
        self.assertNotIn('provider_metadata', json.dumps(history))
        self.assertNotIn('index', json.dumps(history))

    def test_native_required_envelope_fields_and_arguments_stay_required(self):
        original = encode(ToolCall('click', {'x': 12, 'y': 34}), 'native_tool_calls')
        for key in ('id', 'type', 'function'):
            item = copy.deepcopy(original)
            del item[key]
            with self.subTest(key=key), self.assertRaises(ProtocolError):
                decode_calls('explanation', 'native_tool_calls', tool_calls=[item])
        item = copy.deepcopy(original)
        item['function']['arguments'] = 'Arguments: {"x":12,"y":34}'
        with self.assertRaises(ProtocolError):
            decode_calls('', 'native_tool_calls', tool_calls=[item])


if __name__ == '__main__':
    unittest.main()
