"""Declared GUI tools and deterministic execution, independent of output contract.

Unified-schema API: one action-discriminated computer_use tool on a 0-999 grid.
Code-as-action: PyAutoGUI programs plus auxiliary tools, with syntax/scroll checks.
Primitive API: typed functions with image-pixel coordinates.
Adopted tool and action names are attributed in NOTICE.
"""
import ast
import json
import math
import re
import string
from dataclasses import dataclass, replace
from .protocol import ProtocolError, ToolCall

KEYS = set(string.ascii_lowercase + string.digits + string.punctuation + ' ') | {
    'enter', 'return', 'tab', 'space', 'backspace', 'delete', 'esc', 'escape', 'home', 'end',
    'left', 'right', 'up', 'down', 'pageup', 'pagedown', 'insert', 'ctrl', 'ctrlleft', 'ctrlright',
    'alt', 'altleft', 'altright', 'shift', 'shiftleft', 'shiftright', 'win', 'winleft', 'winright',
    'capslock', 'numlock', 'scrolllock', 'printscreen', 'pause', 'apps',
} | {f'f{n}' for n in range(1, 25)}

def obj(properties, required=None):
    return dict(type='object', properties=properties, required=list(properties) if required is None else required, additionalProperties=False)
def number(lo, hi): return dict(type='number', minimum=lo, maximum=hi)
def integer(lo, hi): return dict(type='integer', minimum=lo, maximum=hi)
def choice(values): return dict(type='string', enum=list(values))
TEXT = dict(type='string', maxLength=20000)
KEY_ENUM = sorted(KEYS)
KEY = dict(type='string', enum=KEY_ENUM, description='Use a key from this enum. Multi-character names are case-insensitive (Home = home); single characters are exact. The system key is win, not super.', maxLength=32)
KEY_LIST = dict(type='array', items=KEY, minItems=1, maxItems=8)
BUTTON = choice(['left', 'right', 'middle'])
GRID = dict(type='array', items=integer(0, 999), minItems=2, maxItems=2)
# Keys that can be held during a click or scroll. One short pattern, so each
# action branch that repeats it stays small; the compiler checks the same set.
MODIFIER_KEYS = ('ctrl', 'ctrlleft', 'ctrlright', 'shift', 'shiftleft', 'shiftright',
                 'alt', 'altleft', 'altright', 'win', 'winleft', 'winright')
MODIFIER_TOKEN = '(?:' + '|'.join(sorted(MODIFIER_KEYS, key=len, reverse=True)) + ')'
MODIFIERS = dict(type='string', maxLength=200,
    pattern='^(?:' + MODIFIER_TOKEN + '(?:\\+' + MODIFIER_TOKEN + ')*)?(?![\\s\\S])',
    description='Optional held modifier keys joined by +, e.g. ctrl+shift; allowed (case-insensitive): ' + ', '.join(MODIFIER_KEYS) + '. Empty means none.')
CODE = dict(type='string', minLength=1, maxLength=20000, pattern=r'\S',
    description='Nonblank, syntactically valid Python. pyautogui is imported. Scroll signatures: scroll/hscroll/vscroll(clicks, x=None, y=None, logScreenshot=None, _pause=True).')


def action_schema(actions):
    """One shared discriminated schema for declaration and local validation."""
    props = {'action': choice(actions)}
    for spec in actions.values():
        props.update(spec['properties'])
    for field in set(props) - {'action'}:
        allowed = [name for name, spec in actions.items() if field in spec['properties']]
        required = [name for name, spec in actions.items() if field in spec['required']]
        props[field] = {**props[field], 'description': props[field].get('description', '') +
            ' Allowed only for action: ' + ', '.join(allowed) +
            '. Required for action: ' + (', '.join(required) or 'none') + '.'}
    result = obj(props, ['action'])
    result['anyOf'] = [obj({'action': choice([name]), **spec['properties']}, ['action', *spec['required']])
                       for name, spec in actions.items()]
    return result


def _key_name(value, spec):
    """PyAutoGUI lowercases multi-character key names, so the declared key enum
    and modifier pattern accept any case for them; single characters stay exact."""
    if isinstance(value, str) and (spec.get('enum') == KEY_ENUM and len(value) > 1 or spec.get('pattern') == MODIFIERS['pattern']):
        return value.lower()
    return value


def validate(value, spec, path='arguments'):
    kind = spec['type']
    valid = {'object': isinstance(value, dict), 'array': isinstance(value, list),
             'string': isinstance(value, str), 'number': type(value) in (int, float),
             'integer': type(value) is int or (type(value) is float and value.is_integer()),
             'boolean': type(value) is bool}.get(kind, False)
    if not valid: raise ProtocolError(f'{path} must be {kind}')
    if kind in ('number', 'integer'):
        if (type(value) is float and not math.isfinite(value)) or not spec.get('minimum', value) <= value <= spec.get('maximum', value):
            raise ProtocolError(path + ' is outside the declared range')
    if 'enum' in spec and _key_name(value, spec) not in spec['enum']:
        raise ProtocolError(path + ' is not a declared value')
    if kind == 'string':
        if not spec.get('minLength', 0) <= len(value) <= spec.get('maxLength', 100000):
            raise ProtocolError(path + ' has invalid length')
        if 'pattern' in spec and re.search(spec['pattern'], _key_name(value, spec)) is None:
            raise ProtocolError(path + ' does not match the declared pattern')
    if kind == 'array':
        if not spec.get('minItems', 0) <= len(value) <= spec.get('maxItems', 10000):
            raise ProtocolError(path + ' has invalid length')
        for i, v in enumerate(value): validate(v, spec['items'], f'{path}[{i}]')
    if kind == 'object':
        extra = sorted(set(value)-set(spec['properties']))
        missing = sorted(set(spec['required'])-set(value))
        if extra or missing:
            details = [label + ': ' + ', '.join(names) for label, names in [('unknown', extra), ('missing', missing)] if names]
            raise ProtocolError(path + ' has unknown or missing fields (' + '; '.join(details) + ')')
        for k, v in value.items(): validate(v, spec['properties'][k], path + '.' + k)
        if 'anyOf' in spec:
            # Generated alternatives have disjoint action enums. Validate the
            # selected branch directly so diagnostics name the actual fields.
            branch = next((b for b in spec['anyOf'] if value.get('action') in b['properties']['action']['enum']), None)
            if branch is None:
                raise ProtocolError(path + '.action is not a declared value')
            validate(value, branch, path)


def execution_arguments(value, spec):
    """Use exact integral JSON numbers as Python ints without changing logs."""
    if spec['type'] == 'integer': return int(value)
    if spec['type'] == 'array': return [execution_arguments(v, spec['items']) for v in value]
    if spec['type'] == 'object':
        if 'anyOf' in spec:
            spec = next(b for b in spec['anyOf'] if value['action'] in b['properties']['action']['enum'])
        return {k:execution_arguments(v, spec['properties'][k]) for k,v in value.items()}
    return value

@dataclass
class ExecutionPlan:
    script: str = ''
    terminal: str = ''
    wait_seconds: float = 0
    primitive_count: int | None = 0
    static_gui_call_count: int = 0
    action_categories: tuple = ()
    model_code: bool = False


def _paste(text):
    return ("import subprocess\n"
            "subprocess.run(['xclip', '-selection', 'clipboard'], input=%r.encode('utf-8'), check=True, timeout=5, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            "pyautogui.hotkey('ctrl', 'v')" % text)

def _keys(keys):
    keys = [k.lower() if len(k) > 1 else k for k in keys]
    if any(k not in KEYS for k in keys): raise ProtocolError('unsupported PyAutoGUI key')
    return keys

def _code_check(code):
    if not code.strip(): raise ProtocolError('code cannot be empty')
    try:
        tree = ast.parse(code)
        compile(tree, '<execute_pyautogui_code>', 'exec')
    except (SyntaxError, ValueError, TypeError, RecursionError):
        raise ProtocolError('invalid Python code syntax') from None
    # Matches donor static scroll signature checks; not a Python sandbox or a
    # strict function whitelist. Model code is NEVER executed in this process.
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'pyautogui'):
            continue
        if node.func.attr not in ('scroll', 'hscroll', 'vscroll'): continue
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords): continue
        parameters = ('clicks', 'x', 'y', 'logScreenshot', '_pause')
        if len(node.args) > len(parameters): raise ProtocolError('scroll accepts at most five positional arguments')
        bound = set(parameters[:len(node.args)])
        for keyword in node.keywords:
            if keyword.arg not in parameters or keyword.arg in bound:
                raise ProtocolError('unknown or duplicate scroll argument')
            bound.add(keyword.arg)
        if 'clicks' not in bound: raise ProtocolError('scroll requires clicks')
    return tree

UNIFIED_ACTIONS = {
    'key': obj({'keys': KEY_LIST}), 'type': obj({'text': TEXT}),
    'mouse_move': obj({'coordinate': GRID}),
    'left_click_drag': obj({'coordinate': GRID}),
    **{name: obj({'coordinate': GRID, 'text': MODIFIERS}, ['coordinate']) for name in
       ('left_click', 'right_click', 'middle_click', 'double_click', 'triple_click')},
    **{name: obj({'pixels': integer(-100, 100), 'text': MODIFIERS}, ['pixels']) for name in ('scroll', 'hscroll')},
    'wait': obj({'time': number(0, 60)}, []),
    'terminate': obj({'status': choice(['success', 'failure'])}),
    'answer': obj({'text': TEXT}),
}

CODE_COMPUTER_ACTIONS = {
    'wait': obj({}),
    'terminate': obj({'status': choice(['success', 'failure']), 'answer': TEXT}, ['status']),
}

class ToolGroup:
    def __init__(self, name, size=None):
        if name not in ('unified_schema', 'code_as_action', 'primitive'):
            raise ValueError('unknown tool set')
        self.name = name
        self.size = tuple(size) if size is not None else (1920, 1080)
        self.size_bound = size is not None
        if self.size not in ((1920, 1080), (1280, 720)):
            raise ValueError('unsupported image canvas')
        self.tools = self._definitions()

    def _definitions(self):
        if self.name == 'unified_schema':
            return {'computer_use': action_schema(UNIFIED_ACTIONS)}
        if self.name == 'code_as_action':
            screen = choice([':0'])
            return {
                'take_screenshot': obj({'screen_id': screen}, []),
                'execute_pyautogui_code': obj({'code': CODE, 'screen_id': screen}, ['code']),
                'computer': action_schema(CODE_COMPUTER_ACTIONS),
                'wait_for_state': obj({'seconds': integer(1, 60), 'reason': TEXT}, []),
                'finish_task': obj({'status': choice(['success', 'failure']), 'answer': TEXT}, ['status']),
            }
        xy = obj({'x': integer(0, self.size[0]-1), 'y': integer(0, self.size[1]-1)})
        return {
            'click': obj({**xy['properties'], 'button': BUTTON, 'count': integer(1, 3)}, ['x', 'y']),
            'move': xy, 'drag': obj({'start': xy, 'end': xy, 'button': BUTTON, 'seconds': number(.05, 5)}, ['start', 'end']),
            'type_text': obj({'text': TEXT}), 'press': obj({'key': KEY}), 'hotkey': obj({'keys': KEY_LIST}),
            'key_down': obj({'key': KEY}), 'key_up': obj({'key': KEY}),
            'mouse_down': obj({'button': BUTTON}), 'mouse_up': obj({'button': BUTTON}),
            'scroll': obj({'dx': integer(-100, 100), 'dy': integer(-100, 100)}, ['dy']),
            'wait': obj({'seconds': number(0, 60)}), 'finish': obj({'status': choice(['done', 'failed'])}),
        }

    def describe(self):
        if self.name == 'unified_schema':
            description = ('Unified-schema API: use computer_use(action=...). Coordinates are normalized positions, not cursor-relative displacements: integer [x,y] in [0,999] on each axis, '
                'with 0 at the top/left and 999 at the bottom/right. x increases rightward and y downward. The grid stays the same for either displayed-image size. key uses a key list. type types ASCII and pastes other text. '
                'Clicks require a coordinate; optional text holds modifiers separated by + (e.g. ctrl+shift). '
                'left_click_drag starts at the current cursor and drags to coordinate in 0.5 seconds. '
                'triple_click clicks three times. scroll moves vertically, hscroll horizontally; pixels means signed wheel notches, positive up/right. '
                'scroll/hscroll act at the current cursor and accept only action, pixels and optional text; coordinate is not accepted. '
                'To scroll at a location, first call mouse_move with coordinate, then scroll with pixels. '
                'wait defaults to 1 second. terminate requires success/failure; answer completes with text.\n'
                'The action-specific anyOf branches below define the required and allowed fields. '
                'Modifier text holds only ctrl, shift, alt or win (or their left/right variants) separated by +; to press + itself use action=key. '
                'The system key is win, not super; macOS command/option names are not supported on this Ubuntu desktop.')
        elif self.name == 'code_as_action':
            description = ('Code-as-action: execute_pyautogui_code takes Python code with pyautogui imported. '
                f'The image coordinate canvas is {self.size[0]}x{self.size[1]} pixels. '
                'click/moveTo/dragTo use absolute pixel positions in the displayed image, with origin (0,0) at the top-left, x increasing rightward and y downward. '
                'moveRel/dragRel and their move/drag aliases use displacements from the current cursor in displayed-image pixels, positive right/down. '
                'An omitted relative axis means zero movement on that axis. '
                'The executor maps positions and displacements to desktop pixels; do not scale them yourself. '
                'pyautogui.size(), pyautogui.resolution() and pyautogui.position() use the same image coordinate system. Screen ID defaults to :0, the only screen. '
                'Consecutive GUI operations may be batched in one code call, including variables and loops. '
                'Code must be nonblank and syntactically valid. Static scroll signatures are checked: '
                'scroll/hscroll/vscroll(clicks, x=None, y=None, logScreenshot=None, _pause=True). '
                'This is not a strict function whitelist; other Python/runtime errors may occur during execution. '
                'Coordinate adaptation covers pointer and relative movement, pixel queries, position/size, screenshots and '
                'locateOnScreen/locateCenterOnScreen regions and results. Regions and boxes are (left,top,width,height) in image pixels. '
                'Pointer targets can also be a point, a box to click at its center, or a desktop-template filename. '
                'Saved screenshots use the same dimensions as returned images. '
                'Screen matching still uses desktop-resolution template images; other helpers and direct imports retain their library coordinate systems. '
                'Use code for GUI interaction, not direct filesystem, shell, network, or evaluator access. '
                'take_screenshot observes without acting. wait_for_state defaults to 20 seconds. '
                'computer(action=wait) waits 1 second and accepts no status/answer; computer(action=terminate) requires status and permits answer. '
                'finish_task requires success/failure and permits answer. No run_command or ask_user tool is provided.')
        else:
            description = ('Primitive API: separate click, move, drag, type_text, press, hotkey, key_down/up, mouse_down/up, scroll, wait and finish tools. '
                'Coordinates are absolute pixel positions in the displayed image, with origin (0,0) at the top-left, x increasing rightward and y downward. '
                'They must be inside that image; the executor maps them to the desktop. Do not scale them yourself or use normalized coordinates. '
                'click defaults left/1; drag defaults left/0.5 seconds. type_text types ASCII and pastes other text. '
                'click takes separate integer x and y fields, for example {"x":240,"y":160}. '
                'Double-click uses click with count=2; triple-click uses count=3; right-click uses button="right". '
                'There are no doubleClick, triple_click or rightClick tools. '
                'scroll uses wheel notches: dx positive right, dy positive up, dx defaults to 0. It scrolls at the current mouse position; to scroll a specific area, first move there. '
                'mouse_down and mouse_up require button. Held keys and buttons persist until released. '
                'Use exact declared key names; the system key is win, not super; command/option are not supported on Ubuntu. finish requires done/failed.')
        return description + '\nTool argument schemas (unknown fields are rejected):\n' + json.dumps(self.tools, ensure_ascii=False)

    def native_tools(self):
        return [{'type': 'function', 'function': {'name': name, 'description':
                {'execute_pyautogui_code': 'Execute Python GUI code; see system instructions.',
                 'computer_use': 'Perform one GUI action. The action selects its anyOf schema. scroll/hscroll require pixels and optional text; no coordinate. To scroll at a location, first mouse_move, then scroll.',
                 'computer': 'wait accepts only action. terminate requires status=success/failure and permits answer.',
                 'click': 'Click at separate integer x,y image coordinates. Optional button defaults left; count defaults 1. Use count=2/3 for double/triple click and button=right for right click.'}.get(name, name.replace('_', ' ')),
                'parameters': spec}} for name, spec in self.tools.items()]

    def example(self):
        return {'unified_schema': ToolCall('computer_use', {'action': 'left_click', 'coordinate': [250, 250]}, 'Click the File menu.'),
                'code_as_action': ToolCall('execute_pyautogui_code', {'code': 'pyautogui.click(x=240, y=160)'}, 'Click the File menu.'),
                'primitive': ToolCall('click', {'x': 240, 'y': 160}, 'Click the File menu.')}[self.name]

    def compile(self, call, width, height, desktop_width=1920, desktop_height=1080):
        if call.tool not in self.tools: raise ProtocolError('tool is not declared in selected set: ' + call.tool)
        if (width, height) not in ((1920, 1080), (1280, 720)) or (desktop_width, desktop_height) != (1920, 1080):
            raise ValueError('unexpected screenshot or desktop dimensions')
        if self.size_bound and self.size != (width, height):
            raise ValueError('tool declaration and execution canvas disagree')
        # Formal entry points always bind the canvas. Keep the direct-call API
        # usable without a bound canvas, resolving its validation to this call.
        spec = (self.tools if self.size == (width, height) else ToolGroup(self.name, (width, height)).tools)[call.tool]
        validate(call.arguments, spec)
        call = replace(call, arguments=execution_arguments(call.arguments, spec))
        if self.name == 'unified_schema':
            plan = self._unified_schema(call.arguments, desktop_width, desktop_height)
        elif self.name == 'code_as_action':
            plan = self._code_as_action(call, width, height)
        else:
            plan = self._primitive(call.tool, call.arguments, width, height)
        if plan.script:
            if not plan.model_code:
                tree = ast.parse(plan.script)
                plan.static_gui_call_count = sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == 'pyautogui' for n in ast.walk(tree))
                plan.primitive_count = plan.static_gui_call_count
            plan.script = 'import pyautogui\npyautogui.FAILSAFE = False\n' + plan.script
        return plan

    def compile_calls(self, calls, width, height):
        if not calls:
            raise ProtocolError('action sequence cannot be empty')
        plans = [self.compile(call, width, height) for call in calls]
        if any(plan.terminal for plan in plans[:-1]):
            raise ProtocolError('a completion call must be last in the action sequence')
        return plans

    @staticmethod
    def _pixel(x, y, width, height):
        if not 0 <= x < width or not 0 <= y < height: raise ProtocolError('coordinate outside displayed image')
        return int(x*1920/width), int(y*1080/height)

    def _primitive(self, tool, a, width, height):
        category = tool
        if tool in ('click', 'move'):
            x, y = self._pixel(a['x'], a['y'], width, height)
            script = f'pyautogui.moveTo({x}, {y})' if tool == 'move' else f"pyautogui.click({x}, {y}, clicks={a.get('count', 1)}, interval=0.1, button={a.get('button','left')!r})"
        elif tool == 'drag':
            x,y = self._pixel(**a['start'], width=width, height=height)
            tx,ty = self._pixel(**a['end'], width=width, height=height)
            script = f"pyautogui.moveTo({x}, {y})\npyautogui.dragTo({tx}, {ty}, duration={a.get('seconds',.5)!r}, button={a.get('button','left')!r})"
        elif tool == 'type_text':
            script = f"pyautogui.write({a['text']!r}, interval=0.01)" if a['text'].isascii() else _paste(a['text'])
        elif tool in ('press', 'key_down', 'key_up'):
            key, = _keys([a['key']]);method={'press':'press','key_down':'keyDown','key_up':'keyUp'}[tool]
            script = f"pyautogui.{method}({key!r})"
        elif tool == 'hotkey':
            script = 'pyautogui.hotkey(' + ', '.join(repr(k) for k in _keys(a['keys'])) + ')'
        elif tool in ('mouse_down', 'mouse_up'):
            script = f"pyautogui.{'mouseDown' if tool=='mouse_down' else 'mouseUp'}(button={a['button']!r})"
        elif tool == 'scroll':
            script = f"pyautogui.hscroll({a.get('dx',0)})\npyautogui.scroll({a['dy']})"
        elif tool == 'wait': return ExecutionPlan(wait_seconds=a['seconds'], action_categories=('wait',))
        elif tool == 'finish': return ExecutionPlan(terminal='DONE' if a['status']=='done' else 'FAIL', action_categories=('finish',))
        else: raise ProtocolError('unimplemented tool')
        return ExecutionPlan(script=script, action_categories=(category,))

    def _unified_schema(self, a, width, height):
        action=a['action']
        if action in ('terminate', 'answer'):
            return ExecutionPlan(terminal='FAIL' if a.get('status')=='failure' else 'DONE', action_categories=('finish',))
        if action == 'wait': return ExecutionPlan(wait_seconds=a.get('time',1), action_categories=('wait',))
        modifiers=[]
        if action in ('left_click','right_click','middle_click','double_click','triple_click','scroll','hscroll') and a.get('text'):
            modifiers=_keys(a['text'].split('+'))
            if any(k not in MODIFIER_KEYS for k in modifiers): raise ProtocolError('unsupported modifier key')
        if 'coordinate' in a:
            x,y=a['coordinate'];x=int(x*(width-1)/999);y=int(y*(height-1)/999)
        if action == 'key':
            keys=_keys(a['keys']);method='hotkey' if len(keys)>1 else 'press'
            script='pyautogui.'+method+'('+', '.join(repr(k) for k in keys)+')';category='key'
        elif action == 'type':
            script=f"pyautogui.write({a['text']!r}, interval=0.01)" if a['text'].isascii() else _paste(a['text']);category='type'
        elif action in ('scroll','hscroll'):
            script=f"pyautogui.{action}({a['pixels']})";category='scroll'
        elif action == 'mouse_move': script=f'pyautogui.moveTo({x}, {y})';category='move'
        elif action == 'left_click_drag': script=f'pyautogui.dragTo({x}, {y}, duration=0.5)';category='drag'
        else:
            clicks={'double_click':2,'triple_click':3}.get(action,1)
            button={'right_click':'right','middle_click':'middle'}.get(action,'left')
            script=f'pyautogui.click({x}, {y}, clicks={clicks}, interval=0.1, button={button!r})';category='click'
        lines=[f'pyautogui.keyDown({k!r})' for k in modifiers]+[script]+[f'pyautogui.keyUp({k!r})' for k in reversed(modifiers)]
        return ExecutionPlan(script='\n'.join(lines), action_categories=(category,))

    def _code_as_action(self, call, width, height):
        a=call.arguments;tool=call.tool
        if tool == 'take_screenshot': return ExecutionPlan(action_categories=('observe',))
        if tool == 'wait_for_state': return ExecutionPlan(wait_seconds=a.get('seconds',20), action_categories=('wait',))
        if tool == 'computer' and a['action']=='wait':
            return ExecutionPlan(wait_seconds=1, action_categories=('wait',))
        if tool in ('computer','finish_task'):
            return ExecutionPlan(terminal='DONE' if a['status']=='success' else 'FAIL', action_categories=('finish',))
        tree=_code_check(a['code'])
        categories=[];count=0
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='pyautogui':
                count+=1
                method=node.func.attr
                category=next((cat for cat, methods in {
                    'click': ('click','doubleClick','tripleClick','rightClick','middleClick'),
                    'move': ('moveTo','moveRel','move'), 'drag': ('dragTo','dragRel','drag'),
                    'type': ('write','typewrite'), 'key': ('hotkey','press','keyDown','keyUp'),
                    'scroll': ('scroll','vscroll','hscroll'), 'observe': ('screenshot',),
                }.items() if method in methods),'gui_code')
                if category not in categories: categories.append(category)
        from .coordinate_runtime import prelude
        # The adapter and model source are separate compilation units. Prefixing
        # imports/functions to valid model code would invalidate __future__
        # imports. Execute the unchanged source in the adapted global namespace
        # only inside the owned desktop; this host only builds the script.
        script=prelude(width,height)+ '\nexec(compile(' + repr(a['code']) + \
            ', "<execute_pyautogui_code>", "exec", dont_inherit=True), globals())'
        return ExecutionPlan(script=script, primitive_count=None, static_gui_call_count=count,
                             action_categories=tuple(categories or ['gui_code']), model_code=True)
