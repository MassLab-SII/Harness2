"""v0.2.25 wording: code-as-action query helpers, python_block literal scope; key case unchanged. Never executes actions."""
import json
import unittest

from harness2.prompt import CONTRACTS
from harness2.protocol import ToolCall, decode_response
from harness2.tools import KEY, ToolGroup


class PromptWording(unittest.TestCase):
    def test_code_as_action_query_helpers_carry_the_module_prefix(self):
        for size in ((1920, 1080), (1280, 720)):
            text = ToolGroup('code_as_action', size).describe()
            self.assertIn('pyautogui.size(), pyautogui.resolution() and pyautogui.position()', text)
            self.assertNotIn(', resolution() and position()', text)

    def test_python_literal_rule_is_scoped_to_call_lines(self):
        self.assertIn('These rules apply to the call lines; the content of a string argument', CONTRACTS['python_block'])
        group = ToolGroup('code_as_action', (1920, 1080))
        code = 'for i in range(2):\n    pyautogui.press("down")'
        parsed = decode_response('Action: Move down.\n```python\nexecute_pyautogui_code(code=' + repr(code) + ')\n```',
                                 'python_block', group.tools)
        self.assertEqual(parsed.calls[0].arguments, {'code': code})
        group.compile_calls(parsed.calls, 1920, 1080)  # Compile only.

    def test_key_case_wording_and_local_compatibility_are_unchanged(self):
        self.assertIn('case-insensitive (Home = home)', KEY['description'])
        group = ToolGroup('primitive', (1920, 1080))
        for call in (ToolCall('press', {'key': 'Home'}), ToolCall('hotkey', {'keys': ['Ctrl', 'F4']})):
            with self.subTest(call=json.dumps(call.arguments)):
                self.assertEqual(len(group.compile_calls([call], 1920, 1080)), 1)


if __name__ == '__main__':
    unittest.main()
