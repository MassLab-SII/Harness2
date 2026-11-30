"""Prompt examples must be legal in the selected group; never execute actions."""
import unittest

from harness2.config import matrix
from harness2.prompt import render_prompt
from harness2.protocol import ProtocolError, decode_response, encode
from harness2.tools import ToolGroup


class PromptToolExamples(unittest.TestCase):
    def test_all_python_conditions_reference_the_valid_group_example(self):
        configs = [c for c in matrix() if c.output_contract == 'python_block']
        self.assertEqual(len(configs), 42)
        for config in configs:
            with self.subTest(config=config.id):
                group = ToolGroup(config.tool_set, config.size)
                prompt = render_prompt('python_block', group)
                self.assertNotIn('for example click(x=240, y=160)', prompt)
                self.assertIn('valid example for this tool group below', prompt)
                example = prompt.split('\n\nExample tool call:\n', 1)[1]
                expected = group.example()
                self.assertEqual(example, 'Action: ' + expected.final + '\n' + encode(expected, 'python_block'))
                parsed = decode_response(example, 'python_block', group.tools)
                self.assertFalse(parsed.completion)
                self.assertEqual([(c.tool, c.arguments) for c in parsed.calls], [(expected.tool, expected.arguments)])
                self.assertEqual(len(group.compile_calls(parsed.calls, *config.size)), 1)

    def test_specific_examples_keep_the_correct_tool_names(self):
        names = {'unified_schema': 'computer_use', 'code_as_action': 'execute_pyautogui_code',
                 'primitive': 'click'}
        for name, expected_name in names.items():
            for size in ((1920, 1080), (1280, 720)):
                with self.subTest(group=name, size=size):
                    group = ToolGroup(name, size)
                    example = render_prompt('python_block', group).split('\n\nExample tool call:\n', 1)[1]
                    self.assertEqual(decode_response(example, 'python_block', group.tools).calls[0].tool, expected_name)

    def test_unregistered_click_is_still_rejected_not_repaired(self):
        example = 'Action: Click.\n```python\nclick(x=240, y=160)\n```'
        for name in ('unified_schema', 'code_as_action'):
            for size in ((1920, 1080), (1280, 720)):
                with self.subTest(group=name, size=size):
                    group = ToolGroup(name, size)
                    parsed = decode_response(example, 'python_block', group.tools)
                    with self.assertRaisesRegex(ProtocolError, 'tool is not declared in selected set: click'):
                        group.compile_calls(parsed.calls, *size)

    def test_primitive_click_remains_valid(self):
        example = 'Action: Click.\n```python\nclick(x=240, y=160)\n```'
        for size in ((1920, 1080), (1280, 720)):
            group = ToolGroup('primitive', size)
            parsed = decode_response(example, 'python_block', group.tools)
            self.assertEqual(parsed.calls[0].arguments, {'x': 240, 'y': 160})
            group.compile_calls(parsed.calls, *size)


if __name__ == '__main__':
    unittest.main()
