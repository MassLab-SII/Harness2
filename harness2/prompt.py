"""Common rules + selected tool definition + selected contract; no retention text."""
import json
from .protocol import encode

COMMON = '''You operate a desktop to complete the user's task. Use the declared tools.
Choose one tool call or an ordered sequence of tool calls per decision. Calls execute sequentially in the returned order, never in parallel. You receive the next observation after the sequence. A code tool may contain multiple consecutive GUI operations. A completion call must be last.
Use visible GUI interaction for the task. Do not inspect or modify evaluator files. Do not read hidden task metadata.
Use the declared completion tool when finished or when the task cannot be completed. If you have completed the task, you may instead make an explicit plain-text completion statement such as "Task completed." or "任务已完成。", with no tool calls. This ends the task for grading. Do not declare completion while operations remain pending.
Every call in a sequence must satisfy the selected format and tool schema before any call executes. Do not assume a requested operation succeeded; inspect the resulting screen.
Each Action: description states what you do and to which visible element, for example "Click the Save button" or "Type the sheet name into the Name field", not coordinates.'''
CONTRACTS = {
 'text_json': 'Start with one Action: line with a short description of this decision, then return JSON action objects or nonempty arrays of action objects in execution order. Multiple separate objects/arrays are allowed. Each action has tool (string) and arguments (object). Optional final and reasoning fields are strings. Surrounding explanation, text between calls and Markdown code fences are allowed regardless of the fence label. The harness extracts every outer object/array in appearance order and validates all actions before execution. Do not include example calls or wrapper objects. Every action must be complete; invalid or truncated actions are not skipped, and syntax and arguments are not repaired. Do not use an XML tool-call envelope.',
 'xml_tool_call': '''Start with one Action: line with a short description of this decision, then write each call as one complete <tool_call><function=NAME>...</function></tool_call> block. Surrounding explanations and Markdown fences are allowed; the harness extracts every tool_call block in appearance order. For a sequence, return multiple complete blocks in execution order, optionally separated by explanations. Every extracted call must be valid; incomplete, nested or malformed call blocks are not skipped or repaired.
Each argument is <parameter=NAME>VALUE</parameter>. Values are raw text taken exactly as written; do not escape characters such as & or <. A value ends at its closing </parameter> tag, so it cannot contain the literal tags </parameter>, </function>, <tool_call> or </tool_call>. String values are not JSON quoted. Non-string values use JSON literals. Parameters may span lines. The optional newline immediately after an opening parameter tag and before its closing tag is framing, not part of the value.''',
 'python_block': '''Start with one Action: line with a short description of this decision, then write the tool calls inside a ```python code block. Each line is one call to a declared tool, written as a Python function call with keyword arguments only. Use the declared tool name and arguments in the valid example for this tool group below. Argument values must be literals: strings, numbers, True/False/None, lists (tuples count as lists) or dicts; values cannot contain ```; no variables, expressions, imports or other statements. These rules apply to the call lines; the content of a string argument, such as Python code passed to a code tool, is not restricted by them. Several lines, or several python blocks, form an ordered sequence. Explanations may appear outside the blocks; every fenced block in the response must be a python block. The harness parses the blocks without executing them and validates every call before execution. Incomplete or invalid blocks are not skipped or repaired. Do not return API tool calls.''',
 'json_block': '''Start with one Action: line with a short description of this decision, then write the tool calls inside a ```json code block. Each call is a JSON object {"action_type": "<declared tool name>", "parameters": {<tool arguments>}}; a block may hold one object or a nonempty array of objects. Values cannot contain ```. Several json blocks form an ordered sequence. Explanations may appear outside the blocks; every fenced block in the response must be a json block. Every call is validated before execution. Incomplete or invalid blocks are not skipped or repaired. Do not return API tool calls.''',
 'native_tool_calls': 'Write one Action: line with a short description of this decision in the message content, and return one or more API function tool calls using the registered tools. The tool_calls list defines execution order; the executor runs calls sequentially. Do not encode tool invocations as JSON or XML in message content.',
}

def render_prompt(output_contract, group):
    call = group.example()
    example = encode(call, output_contract)
    if output_contract in ('text_json', 'python_block', 'json_block'):
        example = 'Action: ' + call.final + '\n' + example
    heading = 'Example tool call:'
    if output_contract == 'native_tool_calls':
        # Only the Action: line; the calls themselves use the registered API tools.
        heading = 'Example Action line:'
        example = 'Action: ' + call.final
    return COMMON + '\n\nTools:\n' + group.describe() + '\n\nOutput contract for action responses:\n' + CONTRACTS[output_contract] + '\n\n' + heading + '\n' + example
