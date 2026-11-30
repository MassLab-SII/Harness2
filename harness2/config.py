"""User-selected factors; runtime controls do not expand the matrix.

Since v0.2.22 the formal output contracts are native API tool calls and two
code-block contracts after the official OSWorld PromptAgent action spaces
(pyautogui -> python_block, computer_13 -> json_block). text_json and xml_tool_call
remain supported but are not formal. One shared system prompt.
"""
from dataclasses import asdict, dataclass
from itertools import product
import math

FORMATS = ('native_tool_calls', 'python_block', 'json_block')
LEGACY_FORMATS = ('text_json', 'xml_tool_call')
TOOL_GROUPS = ('unified_schema', 'code_as_action', 'primitive')
IMAGE_COUNTS = (1, 5, 10)
HISTORIES = ('full', 'recent_k', 'step_brief')
RESOLUTIONS = ('1920x1080', '1280x720')
DEFAULT_MAX_DECISIONS = 50

@dataclass(frozen=True)
class HarnessConfig:
    output_contract: str = 'native_tool_calls'
    tool_set: str = 'unified_schema'
    image_count: int = 5
    history_policy: str = 'full'
    resolution: str = '1920x1080'
    recent_k: int | None = None
    max_decisions: int = DEFAULT_MAX_DECISIONS
    pause_seconds: float = 1.0

    def __post_init__(self):
        for name, values in [('output_contract', FORMATS + LEGACY_FORMATS), ('tool_set', TOOL_GROUPS),
                             ('image_count', IMAGE_COUNTS), ('history_policy', HISTORIES),
                             ('resolution', RESOLUTIONS)]:
            if getattr(self, name) not in values:
                raise ValueError(f'Invalid {name}: {getattr(self, name)!r}')
        if type(self.image_count) is not int:
            raise ValueError('image_count must be an integer')
        if self.history_policy == 'recent_k':
            if self.recent_k is not None and (type(self.recent_k) is not int or self.recent_k != self.image_count):
                raise ValueError('recent_k must equal image_count')
            object.__setattr__(self, 'recent_k', self.image_count)
        elif self.recent_k is not None:
            raise ValueError('recent_k applies only to recent_k history')
        if self.history_policy == 'step_brief' and self.image_count != 1:
            raise ValueError('step_brief is paired only with the current image (image_count=1)')
        if type(self.max_decisions) is not int or not 1 <= self.max_decisions <= 1000:
            raise ValueError('max_decisions must be in [1, 1000]')
        if type(self.pause_seconds) not in (int, float) or not math.isfinite(self.pause_seconds) or not 0 <= self.pause_seconds <= 30:
            raise ValueError('pause_seconds must be finite in [0, 30]')

    @property
    def size(self):
        return tuple(map(int, self.resolution.split('x')))

    @property
    def id(self):
        return f'{self.output_contract}__{self.tool_set}__images{self.image_count}__{self.history_policy}__{self.resolution}'

    def to_dict(self):
        return asdict(self)


# Supported image/history pairings: full and recent_k with 1/5/10 images,
# step_brief with the current image only.
PAIRINGS = tuple((n, h) for h in HISTORIES for n in IMAGE_COUNTS if h != 'step_brief' or n == 1)
SELECTIONS = ('main126', 'legacy_contracts84')


def matrix(selection='main126', **runtime):
    """main126 (formal): 3 output contracts x 3 tools x 7 pairings x 2 resolutions.

    legacy_contracts84 keeps text_json/xml_tool_call for contract-level checks only.
    """
    formats = {'main126': FORMATS, 'legacy_contracts84': LEGACY_FORMATS}.get(selection)
    if formats is None:
        raise ValueError('unknown matrix selection')
    return [HarnessConfig(f, t, n, h, r, **runtime)
            for f, t, (n, h), r in product(formats, TOOL_GROUPS, PAIRINGS, RESOLUTIONS)]
