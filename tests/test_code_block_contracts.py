"""python_block / json_block: fenced calls to the selected tool set, parsed not run."""
import unittest
from harness2.completion import completion_declaration
from harness2.protocol import ProtocolError, ToolCall, decode_calls, decode_response, encode
from harness2.tools import ToolGroup


class CodeBlockContracts(unittest.TestCase):
    def setUp(self):
        self.ind = ToolGroup('primitive', (1280, 720))
        self.code = ToolGroup('code_as_action', (1280, 720))
        self.unified = ToolGroup('unified_schema', (1280, 720))

    def args(self, text, contract, group=None):
        return [(c.tool, c.arguments) for c in decode_calls(text, contract, (group or self.ind).tools)]

    def test_python_blocks_in_order_with_prose(self):
        text = ('Action: open and type.\n```python\nclick(x=240, y=160)\ntype_text(text="a & b < c")\n```\n'
                'then\n```py\npress(key="enter")\n```\n```\nwait(seconds=1)\n```')
        self.assertEqual(self.args(text, 'python_block'), [('click', {'x': 240, 'y': 160}),
            ('type_text', {'text': 'a & b < c'}), ('press', {'key': 'enter'}), ('wait', {'seconds': 1})])

    def test_python_block_rejects_code_and_truncation(self):
        for text in ('click(x=1, y=2)', '```python\nx = 1\n```', '```python\nclick(1, 2)\n```',
                     '```python\nclick(x=a, y=2)\n```', '```python\npyautogui.click(1, 2)\n```',
                     '```python\nclick(**{"x": 1})\n```', '```python\nclick(x=1, x=2)\n```',
                     '```python\n\n```', '```python\nclick(x=1, y=2)\n', '```json\n{}\n```',
                     '```python\nclick(x=1+1, y=2)\n```'):
            with self.subTest(text=text), self.assertRaises(ProtocolError):
                decode_calls(text, 'python_block', self.ind.tools)

    def test_json_blocks_objects_and_arrays(self):
        text = ('```json\n{"action_type": "click", "parameters": {"x": 1, "y": 2}}\n```\n'
                '```json\n[{"action_type": "press", "parameters": {"key": "enter"}}]\n```')
        self.assertEqual(self.args(text, 'json_block'), [('click', {'x': 1, 'y': 2}), ('press', {'key': 'enter'})])
        for text in ('{"action_type": "click", "parameters": {}}', '```\n{"action_type": "click", "parameters": {}}\n```',
                     '```json\n{"tool": "click", "arguments": {}}\n```', '```json\n[]\n```',
                     '```json\n{"action_type": "click", "parameters": {}, "extra": 1}\n```',
                     '```json\n{"action_type": "click", "parameters": {"x": 1,}}\n```', '```python\nclick(x=1, y=2)\n```'):
            with self.subTest(text=text), self.assertRaises(ProtocolError):
                decode_calls(text, 'json_block', self.ind.tools)

    def test_round_trip_every_tool_set_including_multiline_code(self):
        code = 'for i in range(3):\n    pyautogui.press("down")\nprint("it\'s done")'
        for group, call in ((self.ind, ToolCall('type_text', {'text': 'quote " and \\ backslash'})),
                            (self.code, ToolCall('execute_pyautogui_code', {'code': code})),
                            (self.unified, ToolCall('computer_use', {'action': 'key', 'keys': ['ctrl', 's']}))):
            for contract in ('python_block', 'json_block'):
                with self.subTest(tool=call.tool, contract=contract):
                    self.assertEqual(self.args(encode(call, contract), contract, group), [(call.tool, call.arguments)])

    def test_review_fixes_labels_inline_tuples_and_backticks(self):
        from harness2.history import describe_decision
        # Description comes from prose, never from a comment inside a code block.
        self.assertEqual(describe_decision('Clicking now.\n```python\n# Action: comment\nclick(x=1, y=2)\n```', 'python_block'),
                         {'description': 'Clicking now.', 'source': 'first_sentence'})
        self.assertEqual(describe_decision('```python\n# Action: comment\nclick(x=1, y=2)\n```', 'python_block')['description'], '')
        # Labels and single-line blocks, as the official parser allows.
        for text in ('```python3\nclick(x=1, y=2)\n```', '```Python\nclick(x=1, y=2)\n```', '```python click(x=1, y=2)```',
                     '```click(x=1, y=2)```', '```python\n    click(x=1, y=2)\n```'):
            with self.subTest(text=text):
                self.assertEqual(self.args(text, 'python_block'), [('click', {'x': 1, 'y': 2})])
        self.assertEqual(self.args('```JSON {"action_type": "click", "parameters": {"x": 1, "y": 2}}```', 'json_block'), [('click', {'x': 1, 'y': 2})])
        for text, contract in (('```bash\nls\n```', 'python_block'), ('```python\nclick(x=1, y=2)\n```', 'json_block'),
                               ('```json\n{"action_type": "click", "parameters": {}}\n```', 'python_block')):
            with self.subTest(text=text), self.assertRaises(ProtocolError):
                decode_calls(text, contract, self.ind.tools)
        # A Python tuple is the declared array.
        calls = decode_calls("```python\ncomputer_use(action='left_click', coordinate=(500, 500))\n```", 'python_block', self.unified.tools)
        self.assertEqual(calls[0].arguments['coordinate'], [500, 500])
        self.unified.compile_calls(calls, 1280, 720)
        # Values with ``` cannot be represented in a fenced block.
        for contract in ('python_block', 'json_block'):
            with self.assertRaises(ProtocolError):
                encode(ToolCall('type_text', {'text': 'use ```code``` here'}), contract)

    def test_native_calls_forbidden_and_completion_blocked_by_fences(self):
        native = [encode(ToolCall('click', {'x': 1, 'y': 2}), 'native_tool_calls')]
        for contract in ('python_block', 'json_block'):
            with self.assertRaises(ProtocolError):
                decode_calls('```python\nclick(x=1, y=2)\n```', contract, self.ind.tools, native)
        self.assertIsNone(completion_declaration('Task completed.\n```python\nfinish(status="done")\n```'))
        parsed = decode_response('Task completed.\n```python\nfinish(status="done")\n```', 'python_block', self.ind.tools)
        self.assertEqual(parsed.calls[0].arguments, {'status': 'done'})
        self.assertTrue(decode_response('Task completed.', 'json_block', self.ind.tools).completion)


if __name__ == '__main__':
    unittest.main()
