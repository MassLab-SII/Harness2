"""One selected contract; JSON and XML tool calls permit extraction, not value repair."""
from dataclasses import dataclass, field
import ast
import json
import re
import textwrap
from .completion import completion_declaration

class ProtocolError(ValueError):
    pass

@dataclass
class ToolCall:
    tool: str
    arguments: dict = field(default_factory=dict)
    final: str = ''
    reasoning: str = ''
    call_id: str = ''

    def to_dict(self):
        return {'tool': self.tool, 'arguments': self.arguments, 'final': self.final,
                'reasoning': self.reasoning, 'call_id': self.call_id}


@dataclass
class ParsedResponse:
    calls: list = field(default_factory=list)
    completion: dict | None = None


def decode_response(text, output_contract, tools=None, tool_calls=None):
    """Shared termination check, otherwise only the selected action parser."""
    if output_contract not in ('text_json', 'xml_tool_call', 'native_tool_calls', 'python_block', 'json_block'):
        raise ProtocolError('unknown contract; restricted code is not implemented')
    declaration = completion_declaration(text, tool_calls, tools or ())
    if declaration:
        return ParsedResponse(completion=declaration)
    return ParsedResponse(calls=decode_calls(text, output_contract, tools, tool_calls))

def _unique_pairs(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ProtocolError('duplicate JSON key: ' + k)
        result[k] = v
    return result

def _bad_constant(value):
    raise ProtocolError('non-finite JSON constant: ' + value)

def strict_json(text):
    try:
        return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_bad_constant)
    except (ValueError, TypeError, RecursionError) as exc:
        if isinstance(exc, ProtocolError):
            raise
        raise ProtocolError('malformed JSON') from None


def _prose_bracket_end(text, start):
    """Recognize a closed non-JSON prose label, never an action container.

    Examples are [Save], [File > Save], and {Save}. Quotes, nested containers,
    key/value punctuation and call-envelope keywords prevent this exception.
    Empty or unclosed delimiters remain errors. Complete JSON remains subject
    to the existing action/coordinate-array rules.
    """
    closing = ']' if text[start] == '[' else '}'
    end = text.find(closing, start + 1)
    if end == -1:
        return None
    label = text[start + 1:end].strip()
    if (not label or re.search(r'[{}\[\]"\'`:;=\\\n\r]', label)
            or re.search(r'\b(?:tool|arguments|function|tool_calls?)\b', label, re.I)):
        return None
    # Prose labels begin with a word (including non-ASCII letters), not a
    # primitive literal or punctuation that could be a malformed JSON array.
    if not label[0].isalpha() or re.match(r'^(?:true|false|null|NaN|Infinity)\b', label):
        return None
    return end + 1

def extract_json_value(text):
    """Extract outer action objects/arrays in appearance order, without repair.

    Each object or array is validated as a whole. Multiple separate containers
    are an ordered sequence too. The scanner respects nesting, quoted braces
    and escaped quotes, and never replaces a bad container with its children.
    """
    try:
        return strict_json(text)
    except ProtocolError as exc:
        if str(exc) != 'malformed JSON':
            raise
    spans = []
    stack = []
    quoted = escaped = False
    start = 0
    skip_until = 0
    for index, char in enumerate(text):
        if index < skip_until:
            continue
        if not stack:
            if char in '{[':
                prose_end = _prose_bracket_end(text, index)
                if prose_end is not None:
                    skip_until = prose_end
                    continue
                start = index
                stack.append(char)
                quoted = escaped = False
            continue
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char in '{[':
            stack.append(char)
        elif char in '}]':
            if stack[-1] != {'}': '{', ']': '['}[char]:
                raise ProtocolError('mismatched JSON delimiters')
            stack.pop()
            if not stack:
                spans.append((start, index + 1))
    if stack:
        raise ProtocolError('unclosed JSON container; truncated output is not repaired')
    # A primitive-only array in prose can be a coordinate annotation. It is
    # never a call candidate. Arrays containing objects/lists remain whole
    # candidates, so examples or nested wrappers cannot be cherry-picked.
    candidates = []
    for begin, end in spans:
        if text[begin] == '[':
            value = strict_json(text[begin:end])
            if value and not any(isinstance(item, (dict, list)) for item in value):
                continue
        candidates.append((begin, end))
    spans = candidates
    if not spans:
        raise ProtocolError('text JSON requires at least one complete action object or array')
    surrounding = []
    previous = 0
    for start, end in spans:
        surrounding.append(text[previous:start])
        previous = end
    surrounding.append(text[previous:])
    surrounding = ''.join(surrounding)
    if re.search(r'</?tool_call\b|<function=', surrounding):
        raise ProtocolError('XML tool_call envelope is forbidden by the selected JSON contract')
    values = []
    for start, end in spans:
        value = strict_json(text[start:end])
        if isinstance(value, list):
            if not value:
                raise ProtocolError('action array cannot be empty')
            values.extend(value)
        else:
            values.append(value)
    return values

def _checked(call):
    if not isinstance(call.tool, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', call.tool):
        raise ProtocolError('invalid tool name')
    if not isinstance(call.arguments, dict) or not all(isinstance(k, str) for k in call.arguments):
        raise ProtocolError('arguments must be an object')
    if not isinstance(call.final, str) or not isinstance(call.reasoning, str):
        raise ProtocolError('final and reasoning must be strings')
    try:
        json.dumps(call.to_dict(), allow_nan=False)
    except (ValueError, TypeError, RecursionError):
        raise ProtocolError('arguments must contain finite JSON values') from None
    return call

def _decode_native(value):
    if not {'id', 'type', 'function'} <= value.keys() or value.get('type') != 'function':
        raise ProtocolError('invalid native tool call envelope')
    function = value['function']
    if not isinstance(value['id'], str) or not value['id']:
        raise ProtocolError('native call ID is required')
    if not isinstance(function, dict) or not {'name', 'arguments'} <= function.keys() or not isinstance(function['arguments'], str):
        raise ProtocolError('native arguments must be JSON text')
    return _checked(ToolCall(function['name'], strict_json(function['arguments']), call_id=value['id']))


def decode_calls(text, output_contract, tools=None, tool_calls=None):
    """The runtime entry point: all selected-contract calls, in response order."""
    if output_contract == 'native_tool_calls':
        if not isinstance(tool_calls, list) or not tool_calls:
            raise ProtocolError('native contract requires one or more tool calls')
        calls = []
        for value in tool_calls:
            if not isinstance(value, dict):
                raise ProtocolError('invalid native tool call envelope')
            # The completed response list defines order. API metadata, including
            # stream indexes, does not become a tool argument or history field.
            calls.append(_decode_native(value))
        if len({call.call_id for call in calls}) != len(calls):
            raise ProtocolError('native call IDs must be unique')
        return calls
    if tool_calls:
        raise ProtocolError('native tool calls are forbidden by the selected text contract')
    if not isinstance(text, str) or not text.strip() or len(text) > 200000:
        raise ProtocolError('empty or oversized response')
    if output_contract == 'text_json':
        value = extract_json_value(text)
        values = value if isinstance(value, list) else [value]
        if not values:
            raise ProtocolError('action array cannot be empty')
        calls = []
        for value in values:
            if not isinstance(value, dict) or not {'tool', 'arguments'} <= value.keys() or value.keys()-{'tool', 'arguments', 'final', 'reasoning'}:
                raise ProtocolError('each JSON action requires tool and arguments; only final/reasoning are optional')
            calls.append(_checked(ToolCall(**value)))
        return calls
    if output_contract == 'xml_tool_call':
        return [_decode_xml(block, tools, description)
                for block, description in extract_xml_blocks(text)]
    if output_contract == 'python_block':
        return [call for body in code_blocks(text, ('python', '')) for call in _decode_python(body)]
    if output_contract == 'json_block':
        return [call for body in code_blocks(text, ('json',)) for call in _decode_json_block(body)]
    raise ProtocolError('unknown contract; restricted code is not implemented')


# Code-block contracts, after the official OSWorld PromptAgent action spaces:
# pyautogui (```python```) and computer_13 (```json``` action_type/parameters).
# Here both express calls to the selected tool set; blocks are parsed, never run.
# As in the official parser, an optional label word followed by whitespace
# (newline or space) opens the block; otherwise the content starts right away.
_FENCE = re.compile(r'```(?:([A-Za-z0-9_+-]*)(?=\s))?([\s\S]*?)```')
_LABELS = {'python': 'python', 'py': 'python', 'python3': 'python', 'json': 'json'}


def code_blocks(text, labels):
    """Every fenced block in order. All must carry an accepted label."""
    if text.count('```') % 2:
        raise ProtocolError('unclosed code block; truncated output is not repaired')
    blocks = []
    for match in _FENCE.finditer(text):
        label = (match.group(1) or '').lower()
        if label and label not in _LABELS:
            # An unknown leading word is code, e.g. ```click(...)``` or a typo.
            label = ''
        if label not in labels and _LABELS.get(label) not in labels:
            raise ProtocolError('code block label must be ' + ' or '.join(repr(l) for l in labels if l) +
                                (' (or none)' if '' in labels else '') + ', not ' + repr(label))
        blocks.append(match.group(2) if match.group(1) and label else (match.group(1) or '') + match.group(2))
    if not blocks:
        raise ProtocolError('response requires at least one complete code block')
    return blocks


def _decode_python(body):
    try:
        tree = ast.parse(textwrap.dedent(body).strip())
    except (SyntaxError, ValueError, RecursionError):
        raise ProtocolError('python block is not valid Python syntax') from None
    if not tree.body:
        raise ProtocolError('python block contains no tool call')
    calls = []
    for node in tree.body:
        call = node.value if isinstance(node, ast.Expr) else None
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            raise ProtocolError('each python statement must be one tool call such as click(x=1, y=2)')
        if call.args or any(k.arg is None for k in call.keywords):
            raise ProtocolError('tool call arguments must be keyword arguments')
        arguments = {}
        for keyword in call.keywords:
            if keyword.arg in arguments:  # ast.parse accepts repeats; only the compiler rejects them
                raise ProtocolError('duplicate tool call argument: ' + keyword.arg)
            try:
                arguments[keyword.arg] = _tuples_as_lists(ast.literal_eval(keyword.value))
            except (ValueError, TypeError, SyntaxError, RecursionError):
                raise ProtocolError('tool call arguments must be literals') from None
        calls.append(_checked(ToolCall(call.func.id, arguments)))
    return calls


def _tuples_as_lists(value):
    # A Python tuple literal is the same sequence a JSON array declares.
    if isinstance(value, (tuple, list)): return [_tuples_as_lists(v) for v in value]
    if isinstance(value, dict): return {k: _tuples_as_lists(v) for k, v in value.items()}
    return value


def _decode_json_block(body):
    value = strict_json(body.strip())
    values = value if isinstance(value, list) else [value]
    if not values:
        raise ProtocolError('action array cannot be empty')
    calls = []
    for item in values:
        if not isinstance(item, dict) or set(item) != {'action_type', 'parameters'} or not isinstance(item['parameters'], dict):
            raise ProtocolError('each JSON action must be {"action_type": ..., "parameters": {...}}')
        calls.append(_checked(ToolCall(item['action_type'], item['parameters'])))
    return calls


def _python_literal(value):
    if isinstance(value, dict): return '{' + ', '.join(f'{_python_literal(k)}: {_python_literal(v)}' for k, v in value.items()) + '}'
    if isinstance(value, list): return '[' + ', '.join(_python_literal(v) for v in value) + ']'
    return repr(value)


def decode(text, output_contract, tools=None, tool_calls=None):
    """Single-call convenience API; runtime and CLI use decode_calls."""
    calls = decode_calls(text, output_contract, tools, tool_calls)
    if len(calls) != 1:
        raise ProtocolError('single-call decoder received an action sequence; use decode_calls')
    return calls[0]

# The function= / parameter= syntax is not an XML document. As in the reference
# parser, parameter values are raw text: no entity decoding or escaping.
# A value ends at its closing tag, so it cannot contain the literal call tags.
_RESERVED_TAGS = ('</parameter>', '</function>', '<tool_call>', '</tool_call>')

def extract_xml_blocks(text):
    """Extract every tool_call block in order, ignoring outside prose.

    An Action line is optional metadata. Markdown fences are outside text too.
    Never drop a broken call from a sequence: nested, incomplete or mismatched
    tool_call delimiters fail the response before any execution. Literal call
    delimiters inside string arguments must still be XML-escaped.
    """
    blocks = []
    opened = None
    previous_end = 0
    description = ''
    for token in re.finditer(r'</?tool_call\b[^>]*(?:>|$)', text):
        marker = token.group()
        if marker == '<tool_call>':
            if opened is not None:
                raise ProtocolError('nested tool_call blocks are not allowed')
            opened = token.start()
            descriptions = re.findall(r'(?m)^[ \t]*Action:[ \t]*([^\r\n]+)', text[previous_end:opened])
            description = descriptions[-1].strip() if descriptions else ''
        elif marker == '</tool_call>':
            if opened is None:
                raise ProtocolError('tool_call closing tag has no opening tag')
            blocks.append((text[opened:token.end()], description))
            opened = None
            previous_end = token.end()
        else:
            raise ProtocolError('malformed tool_call delimiter')
    if opened is not None:
        raise ProtocolError('unclosed tool_call block; truncated output is not repaired')
    if not blocks:
        raise ProtocolError('the XML contract requires at least one complete tool_call block')
    return blocks


def _decode_xml(text, tools, final=''):
    match = re.fullmatch(r'\s*<tool_call>\s*<function=([A-Za-z][A-Za-z0-9_]*)>([\s\S]*?)</function>\s*</tool_call>\s*', text)
    if not match:
        raise ProtocolError('expected one tool_call/function block')
    name, body = match.groups()
    if tools is None or name not in tools:
        raise ProtocolError('XML function is not in selected tool set')
    properties = tools[name]['properties']
    arguments = {}
    while body.strip():
        part = re.match(r'\s*<parameter=([A-Za-z][A-Za-z0-9_]*)>([\s\S]*?)</parameter>', body)
        if not part:
            raise ProtocolError('unexpected XML parameter syntax')
        key, raw = part.groups()
        if key in arguments or key not in properties:
            raise ProtocolError('duplicate or unknown XML parameter')
        # A single optional framing newline is structural; preserve string data.
        if raw.startswith('\r\n'): raw = raw[2:]
        elif raw.startswith('\n'): raw = raw[1:]
        if raw.endswith('\r\n'): raw = raw[:-2]
        elif raw.endswith('\n'): raw = raw[:-1]
        arguments[key] = raw if properties[key]['type'] == 'string' else strict_json(raw.strip())
        body = body[part.end():]
    return _checked(ToolCall(name, arguments, final=final))

def encode(call, output_contract):
    _checked(call)
    if output_contract == 'text_json':
        return json.dumps({'tool': call.tool, 'arguments': call.arguments}, ensure_ascii=False, allow_nan=False)
    if output_contract == 'xml_tool_call':
        bits = ['Action: ' + (call.final or 'Use the selected tool.').replace('\n', ' ').replace('\r', ' '),
                '<tool_call>', '<function=' + call.tool + '>']
        for name, value in call.arguments.items():
            raw = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
            if any(tag in raw for tag in _RESERVED_TAGS):
                raise ProtocolError('XML tool_call values cannot contain literal call tags')
            # Appending LF after a data CR would form a framing CRLF, losing
            # the data CR on decode. The closing framing newline is optional.
            tail = '' if raw.endswith('\r') else '\n'
            bits.append('<parameter=' + name + '>\n' + raw + tail + '</parameter>')
        return '\n'.join(bits + ['</function>', '</tool_call>'])
    if output_contract in ('python_block', 'json_block') and '```' in json.dumps(call.arguments, ensure_ascii=False):
        raise ProtocolError('code-block values cannot contain ```')
    if output_contract == 'python_block':
        return '```python\n' + call.tool + '(' + ', '.join(f'{k}={_python_literal(v)}' for k, v in call.arguments.items()) + ')\n```'
    if output_contract == 'json_block':
        return '```json\n' + json.dumps({'action_type': call.tool, 'parameters': call.arguments}, ensure_ascii=False, allow_nan=False) + '\n```'
    if output_contract == 'native_tool_calls':
        return {'id': call.call_id or 'example_call', 'type': 'function', 'function': {
            'name': call.tool, 'arguments': json.dumps(call.arguments, ensure_ascii=False, allow_nan=False)}}
    raise ProtocolError('unsupported output contract')
