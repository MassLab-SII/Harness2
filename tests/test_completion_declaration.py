"""Completion is a declared stop, not a successful score or a repaired call."""
import json
from pathlib import Path
import tempfile
import unittest
from harness2.completion import completion_declaration
from harness2.config import HarnessConfig, matrix
from harness2.protocol import ProtocolError, ToolCall, decode_response, encode
from harness2.provider import ModelResponse
from harness2.tools import ToolGroup
from test_retry_sequences import Provider, Backend, run, response


class CompletionDeclarations(unittest.TestCase):
    def test_explicit_english_and_chinese_declarations(self):
        for text in ('Done.', 'Task completed.', 'The task is complete.', 'The task has been successfully completed.',
                     'I have completed the task.', "I've finished the task.", "I'm done.",
                     'All requested steps have been completed successfully.',
                     '任务已完成。', '我完成了', '我已经完成了任务。', '我已完成你要求的所有操作。',
                     '已按照您的要求完成任务。', '所有要求均已完成。',
                     'Done. The file is saved.', 'Final answer: Task completed.', '**Task completed.**',
                     '任务已完成，文件已经保存。', '我已经成功完成了任务。', '任务已顺利完成。',
                     'Completed all requested tasks.'):
            with self.subTest(text=text): self.assertIsNotNone(completion_declaration(text))

    def test_noncompletion_negation_questions_plans_and_quotes_do_not_stop(self):
        for text in ('', 'OK', 'I will click the button.', 'finish_reason=stop',
                     'I will complete the task.', 'The task is not complete.', 'Task not completed yet.',
                     'I have not completed the task.', 'I have completed the first step.',
                     'If that worked, task completed.', 'I think the task is complete.', 'Task completed?',
                     'Done. Next, I will save the file.', '任务尚未完成。', '我没有完成任务。', '我完成了第一步。',
                     '完成任务', '请完成任务。', '任务已完成吗？', '任务已完成，但是还需要保存。',
                     '如果保存成功，任务已完成。', '任务似乎已完成。', '接下来完成任务。',
                     'Example:\nTask completed.', '"Task completed."', '> Task completed.',
                     'The screen says:\nTask completed.', '示例：\n任务已完成。', '```\nTask completed.\n```'):
            with self.subTest(text=text): self.assertIsNone(completion_declaration(text))

    def test_valid_or_broken_invocations_are_not_absence_of_calls(self):
        group=ToolGroup('primitive')
        for body in ('Task completed.\n{"tool":"click","arguments":{"x":1,"y":2}}',
                     'Task completed.\n{"tool":', '任务已完成。\n<tool_call><function=click>',
                     'Task completed.\npyautogui.click(1, 2)', 'Task completed.\nclick (1, 2)',
                     'Task completed.\n```python\nclick(1,2)\n```', 'Task completed.\n{"final":"done"}',
                     'Task completed.\n"tool": "click"', 'Task completed.\nunknown_tool (x=1)'):
            with self.subTest(body=body): self.assertIsNone(completion_declaration(body, tool_names=group.tools))
        for calls in ([encode(group.example(), 'native_tool_calls')], [{}], {}, '', False):
            with self.subTest(calls=calls): self.assertIsNone(completion_declaration('Task completed.', calls))

    def test_prose_punctuation_does_not_block_declarations(self):
        # Real v0.2.5 GLM declarations were rejected for parentheses/backticks; these must stop.
        for text in ('The toggle is enabled (shown in orange). Task completed.',
                     'The field shows `/home/user/Desktop`. Task completed.', 'Saved via File > Save. Task completed.',
                     'Action: Confirm the result (file saved).\nTask completed.', 'Task completed (file saved).',
                     '任务已完成（文件已保存）。', 'The dialog closed when I clicked Save. Task completed.',
                     'Step 1: open settings -> done. Task completed.', 'Action: Task completed.'):
            with self.subTest(text=text): self.assertIsNotNone(completion_declaration(text))
        for text in ("Done. Next I'll click OK.", 'Task completed. Wait, the dialog is still open.',
                     'Task completed. Then I will save.', 'Task completed (not yet saved).', '任务已完成（还没保存）。',
                     'I could not complete the task.', 'Task completed.\n[{"tool":"x"}]', 'Task completed. {tool: click}',
                     "Task completed.\nexecute_pyautogui_code(code='x')"):
            with self.subTest(text=text): self.assertIsNone(completion_declaration(text))

    def test_multiline_quotes_and_contradictory_statements_do_not_stop(self):
        for text in ('"\nTask completed.\n"', '“\n任务已完成。\n”', "'\nTask completed.\n'",
                     'The task is "not "completed.', "I haven't finished the task. Task completed."):
            with self.subTest(text=text): self.assertIsNone(completion_declaration(text))

    def test_common_rule_is_available_in_all_126_configurations(self):
        for config in matrix()+matrix('legacy_contracts84'):
            group=ToolGroup(config.tool_set)
            for text in ('Task completed.', '我完成了。'):
                parsed=decode_response(text,config.output_contract,group.tools,[])
                self.assertTrue(parsed.completion); self.assertEqual(parsed.calls,[])
        with self.assertRaises(ProtocolError): decode_response('Task completed.','code')

    def test_actual_call_takes_precedence_over_completion_text(self):
        group=ToolGroup('primitive');call=group.example()
        for contract in ('text_json','xml_tool_call','native_tool_calls'):
            value=response([call],contract)
            if contract=='text_json': value.content='Task completed.\n'+value.content
            elif contract=='xml_tool_call': value.content=value.content.replace('Action: Click the menu.', 'Action: Task completed.')
            else: value.content='Task completed.'
            parsed=decode_response(value.content,contract,group.tools,value.tool_calls)
            self.assertIsNone(parsed.completion);self.assertEqual(parsed.calls[0].arguments,call.arguments)
        for body in ('Task completed.\n{"tool":', 'Task completed.\n<tool_call>'):
            with self.assertRaises(ProtocolError): decode_response(body,'text_json',group.tools)


class CompletionLoop(unittest.TestCase):
    def test_completion_grades_real_score_without_action_or_retry(self):
        for contract in ('text_json','xml_tool_call','native_tool_calls'):
            with self.subTest(contract=contract), tempfile.TemporaryDirectory() as td:
                provider=Provider([ModelResponse('Task completed.',usage={'total_tokens':17})]);backend=Backend()
                result=run(HarnessConfig(output_contract=contract),provider,backend,Path(td)/'episode')
                self.assertEqual(result['score'],.75);self.assertEqual(result['score_source'],'osworld_grader')
                self.assertEqual(result['terminal'],'completion_declaration');self.assertEqual(result['protocol_errors'],0)
                self.assertEqual(len(provider.inputs),1);self.assertFalse(backend.calls);self.assertEqual(backend.grades,1)
                self.assertTrue(backend.closed);self.assertEqual(result['usage']['total_tokens'],17)
                self.assertTrue((Path(td)/'episode/decision_001/completion.json').exists())
                self.assertEqual(json.loads((Path(td)/'episode/decision_001/calls.json').read_text()),[])
                self.assertFalse(list((Path(td)/'episode/decision_001').glob('action_*')))

    def test_declaration_on_later_format_attempt_stops_retries(self):
        provider=Provider([ModelResponse('bad output'),ModelResponse('任务已完成。')]);backend=Backend()
        with tempfile.TemporaryDirectory() as td: result=run(HarnessConfig(),provider,backend,Path(td)/'episode')
        self.assertEqual(result['protocol_errors'],1);self.assertEqual(result['score'],.75)
        self.assertEqual(result['decisions'],1);self.assertEqual(len(provider.inputs),2)
        self.assertEqual(provider.inputs[0],provider.inputs[1]);self.assertFalse(backend.calls)

    def test_reasoning_or_finish_reason_alone_does_not_trigger_completion(self):
        for value in (ModelResponse('',reasoning='Task completed.',finish_reason='stop'),
                      ModelResponse('I will click.',reasoning='任务已完成。',finish_reason='stop')):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as td:
                provider=Provider([value]*3);backend=Backend()
                result=run(HarnessConfig(),provider,backend,Path(td)/'episode')
                self.assertEqual(result['score_source'],'format_retry_exhausted')
                self.assertEqual(result['score'],0);self.assertEqual(backend.grades,0)

    def test_completion_after_previous_actions_only_grades(self):
        provider=Provider([response([ToolCall('click',{'x':10,'y':20})],'text_json'),ModelResponse('Done.')]);backend=Backend()
        with tempfile.TemporaryDirectory() as td:
            result=run(HarnessConfig('text_json',tool_set='primitive'),provider,backend,Path(td)/'episode')
        self.assertEqual(result['decisions'],2);self.assertEqual(len(backend.calls),1)
        self.assertEqual(backend.grades,1);self.assertEqual(result['score'],.75)

    def test_grader_failure_after_declaration_stays_unscored(self):
        provider=Provider([ModelResponse('Done.')]);backend=Backend()
        def fail(): backend.grades+=1;raise RuntimeError('synthetic grader failure')
        backend.evaluate=fail
        with tempfile.TemporaryDirectory() as td: result=run(HarnessConfig(),provider,backend,Path(td)/'episode')
        self.assertEqual(result['status'],'grader_error');self.assertIsNone(result['score'])
        self.assertEqual(result['terminal'],'completion_declaration');self.assertEqual(len(provider.inputs),1)
        self.assertTrue(backend.closed);self.assertFalse(backend.calls)


if __name__=='__main__':unittest.main()
