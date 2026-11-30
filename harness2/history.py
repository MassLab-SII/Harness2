"""Rebuild model context from raw turns; image and action selection never leak."""
import base64
import io
import json
import re
import struct
from dataclasses import dataclass, field
from .protocol import ToolCall

@dataclass
class Turn:
    decision: int
    input_text: str
    image: bytes
    response: str
    provider_reasoning: str = ''
    call: ToolCall | None = None
    receipt: dict | None = None
    assistant_message: dict = field(default_factory=dict)
    action_categories: tuple = ()
    calls: list = field(default_factory=list)
    description: str = ''


def png_size(image):
    if not isinstance(image, bytes) or len(image) < 24 or image[:8] != b'\x89PNG\r\n\x1a\n' or image[12:16] != b'IHDR':
        raise ValueError('observation must be a PNG screenshot')
    width, height = struct.unpack('>II', image[16:24])
    if min(width, height) < 1: raise ValueError('invalid PNG canvas')
    return width, height


def validate_screenshot(image):
    """Validate once at the observation boundary before any model request."""
    if png_size(image) != (1920, 1080):
        raise ValueError('desktop must remain 1920x1080')
    from PIL import Image
    try:
        with Image.open(io.BytesIO(image)) as source:
            if source.format != 'PNG':
                raise ValueError('observation must be PNG')
            source.verify()
        # CRC/container verification and pixel decompression check different
        # failures. Neither a header nor a successful resize alone is enough.
        with Image.open(io.BytesIO(image)) as source:
            source.load()
    except (OSError, SyntaxError, ValueError) as exc:
        raise ValueError('observation PNG is corrupt or incomplete') from exc
    return image


def present_image(image, size):
    if png_size(image) != (1920, 1080):
        raise ValueError('desktop must remain 1920x1080')
    if size == (1920,1080): return image
    if size != (1280,720): raise ValueError('unsupported presentation size')
    from PIL import Image
    out=io.BytesIO()
    with Image.open(io.BytesIO(image)) as source:
        source.convert('RGB').resize(size, Image.Resampling.LANCZOS).save(out, format='PNG')
    return out.getvalue()


def image_block(image):
    png_size(image)
    return {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(image).decode('ascii')}}


def text_block(text): return {'type':'text','text':text}


REASONING_REPLAY = ('provider_fields', 'omit')
REASONING_FIELDS = ('reasoning_content', 'reasoning')
OMITTED_SCREENSHOT = '[This screenshot has been omitted.]'
# Tolerates Markdown wrappers models commonly add: bullets, headings, quotes,
# **bold** labels/values and a full-width colon.
_ACTION_LINE = re.compile(r'(?mi)^[ \t]*(?:[-*>#]+[ \t]*)*\**[ \t]*action[ \t]*\**[ \t]*[:：][ \t]*\**[ \t]*([^\r\n]*\S)')
_XML_BLOCK = re.compile(r'<tool_call\b[\s\S]*?</tool_call>')


_FENCE = re.compile(r'```[\s\S]*?(?:```|$)')
_CALL_START = re.compile(r'\{\s*"|\[\s*\{|<tool_call|<function=')
_SENTENCE_END = re.compile(r'^(.+?[.!?。！？])(?=\s|$)')
# Arguments that are screen positions are never rendered: without the image
# they carry no meaning. Everything else (text, keys, amounts, status) is.
_POSITION_ARGUMENTS = {'coordinate', 'x', 'y', 'start', 'end', 'screen_id'}
_MAIN_ARGUMENT = ('text', 'keys', 'key')


def describe_decision(content, output_contract):
    """{'description', 'source'}: Action: line(s), else the first prose sentence."""
    text = content if isinstance(content, str) else ''
    if output_contract == 'xml_tool_call':
        text = _XML_BLOCK.sub('\n', text)
    # Descriptions live in prose; code-block content (e.g. comments) never counts.
    text = _FENCE.sub('\n', text)
    lines = [' '.join(m.strip('*').split()) for m in _ACTION_LINE.findall(text)]
    description = '; '.join(line for line in lines if line)
    if description:
        return {'description': description[:300], 'source': 'action_line'}
    for line in text.splitlines():
        line = _CALL_START.split(line, 1)[0]
        line = re.sub(r'^[ \t]*(?:[-*>#]+[ \t]*)*', '', line).replace('**', '').strip()
        if not line or not re.search(r'\w', line):
            continue
        sentence = _SENTENCE_END.match(line)
        return {'description': ' '.join((sentence.group(1) if sentence else line).split())[:300], 'source': 'first_sentence'}
    return {'description': '', 'source': ''}


def action_description(content, output_contract):
    return describe_decision(content, output_contract)['description']


def _render_call(call, categories):
    """A call without positions, e.g. type_text "abc", press enter, click."""
    if call.tool == 'execute_pyautogui_code':
        return 'pyautogui code (' + (', '.join(categories) or 'gui_code') + ')'
    args = dict(call.arguments or {})
    name = args.pop('action', call.tool) if call.tool in ('computer_use', 'computer') else call.tool
    parts = [name]
    if call.tool == 'computer_use' and name not in ('type', 'answer'):
        modifiers = args.pop('text', '')  # unified-schema click/scroll text holds held keys
        if modifiers: parts.append('modifiers=' + modifiers[:40])
    for key in _MAIN_ARGUMENT:
        if key in args:
            value = args.pop(key)
            if isinstance(value, list): parts.append('+'.join(map(str, value)))
            elif key == 'text': parts.append(json.dumps(value[:80] + ('…' if len(value) > 80 else ''), ensure_ascii=False))
            else: parts.append(str(value))
            break
    for key, value in args.items():
        if key in _POSITION_ARGUMENTS or isinstance(value, (dict, list)):
            continue
        if isinstance(value, str): value = value[:40]
        parts.append(f'{key}={value}')
    return ' '.join(parts)


def operation_line(turn):
    """One Previous operations row: the model's description, else calls without positions."""
    if turn.description:
        return f'Step {turn.decision}: {turn.description}'
    calls = [_render_call(c, turn.action_categories) for c in turn.calls if c is not None]
    if not calls:
        return f'Step {turn.decision}: (no description) ' + (', '.join(turn.action_categories) or 'invalid tool call')
    return f'Step {turn.decision}: ' + '; '.join(calls)


def _native_history_call(call):
    # Keep the original argument string/ID, but omit API envelope metadata from
    # replay. Raw provider responses retain it for audit. Malformed historical
    # calls remain data for the pairing check below, never repaired invocations.
    if (isinstance(call, dict) and {'id', 'type', 'function'} <= call.keys()
            and isinstance(call['function'], dict)
            and {'name', 'arguments'} <= call['function'].keys()):
        return {'id': call['id'], 'type': call['type'], 'function': {
            'name': call['function']['name'], 'arguments': call['function']['arguments']}}
    return call


def _assistant(turn, native, reasoning_replay):
    # Provider reasoning stays in its API field, never spliced into action
    # text; reasoning_replay=omit removes those fields from replay only.
    message=dict(turn.assistant_message or {'role':'assistant','content':turn.response})
    message['role']='assistant'
    if reasoning_replay == 'omit':
        for name in REASONING_FIELDS: message.pop(name, None)
    if native and isinstance(message.get('tool_calls'), list):
        message['tool_calls'] = [_native_history_call(c) for c in message['tool_calls']]
    if not native and message.get('tool_calls'):
        message = {'role': 'assistant', 'content': json.dumps(message, ensure_ascii=False)}
    return message


def _assistant_messages(turn, native, reasoning_replay):
    message=_assistant(turn,native,reasoning_replay)
    calls=message.get('tool_calls') or []
    if not (native and calls):
        return [message]
    # Replaying malformed calls can make the *next* API request invalid.
    # Preserve those verbatim as data, without granting a native invocation.
    ids=[c.get('id') for c in calls if isinstance(c,dict)]
    can_pair=(len(ids)==len(calls) and all(isinstance(v,str) and v for v in ids) and len(set(ids))==len(ids)
              and all(isinstance(c.get('function'),dict) and isinstance(c['function'].get('arguments'),str) for c in calls))
    if not can_pair:
        return [{'role':'assistant','content':json.dumps(message,ensure_ascii=False)}]
    # One neutral empty tool reply per call; the result is the next screenshot.
    return [message]+[{'role':'tool','tool_call_id':c['id'],'content':''} for c in calls]


def build_messages(config, system_prompt, task, turns, current_image, reasoning_replay='provider_fields'):
    """Chronological context: each retained decision follows the screenshot it saw.

    Screenshots S_1..S_t (S_t current) keep their positions; only the newest
    image_count are images, older positions hold a fixed placeholder. full keeps
    every decision as messages; recent_k keeps the last K=image_count decisions
    and lists earlier ones under Previous operations; step_brief lists all
    decisions there. Previous operations use the model's own Action: lines.
    """
    if png_size(current_image) != (1920,1080): raise ValueError('unexpected desktop dimensions')
    if reasoning_replay not in REASONING_REPLAY: raise ValueError('unknown reasoning replay policy')
    # Failed format attempts are logs only, never model-visible history.
    turns = [t for t in turns if (t.receipt or {}).get('status') != 'protocol_error']
    native=config.output_contract=='native_tool_calls'
    if config.history_policy=='full': window, listed = turns, []
    elif config.history_policy=='recent_k':
        window = turns[-config.recent_k:]; listed = turns[:len(turns)-len(window)]
    else: window, listed = [], turns
    shown = {t.decision for t in turns[max(0, len(turns)-(config.image_count-1)):]}
    def screenshot(turn):
        if turn.decision in shown: return image_block(present_image(turn.image,config.size))
        return text_block(OMITTED_SCREENSHOT)
    text = task
    if listed:
        text += '\n\nPrevious operations:\n' + '\n'.join(operation_line(t) for t in listed)
    current = image_block(present_image(current_image,config.size))
    messages=[{'role':'system','content':system_prompt}]
    first = [text_block(text)]
    for turn in window:
        messages.append({'role':'user','content':first+[screenshot(turn)]}); first=[]
        messages.extend(_assistant_messages(turn,native,reasoning_replay))
    messages.append({'role':'user','content':first+[current]})
    return messages,''
