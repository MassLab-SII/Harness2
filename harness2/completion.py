"""Deterministic recognition of explicit, call-free completion statements.

This is a common termination policy, not an extra model call or an assessment
of task success. The OSWorld grader still determines the score. Recognized
forms are deliberately explicit; ambiguous text remains a format error.
"""
import re
import unicodedata

POLICY = {'version': 3, 'declaration_without_calls': 'osworld_grader',
          'source': 'assistant_content_only', 'languages': ['en', 'zh'],
          'requires_no_call_syntax': True, 'rewrites_tool_calls': False}

# A partial or malformed invocation is not the absence of an invocation. Only
# invocation-shaped text counts: JSON objects/arrays of objects, call-envelope
# keys, XML call tags, code fences, dotted or keyword-argument calls and
# snake_case calls. Ordinary prose punctuation such as (shown in orange),
# `/home/user/Desktop` or File > Save does not.
_CALL_SYNTAX = re.compile(
    r'[{\[]\s*["{\[]|\{\s*\w+\s*:|```|</?\s*(?:tool_call|function|parameter)\b|<function=|<parameter=|'
    r'\b(?:tool(?:_calls?)?|function_call|function|arguments)["\']?\s*[:=]|'
    r'\b[a-z_]\w*(?:\.\w+)+\s*\(|\b[a-z_]\w*\s*\([^()\n]*=|\b[a-z]+_\w*\s*\(', re.I)
_SENTENCE = r'[^.!?。！？\n]'
_UNRESOLVED = re.compile(
    r'\b(?:i|we)\s+(?:still\s+)?(?:need to|must|have to)\s+'
    r'(?:save|click|press|type|paste|open|close|select|change|set|move|drag|scroll|confirm|apply|submit|finish|complete)\b|'
    r'\b(?:is|are|remains?)\s+still\s+pending\b|'
    r'\bstill\s+(?:open|opened|visible|showing|displayed|pending|unsaved|running|not)\b|'
    r'\b(?:not|never)\s+(?:(?:yet|fully|completely|quite)\s+)*(?:done|complete(?:d)?|finished)\b|'
    r"\b(?:haven't|hasn't|have not|has not|didn't|did not|cannot|can't|could not|couldn't|unable to)\s+(?:yet\s+)?(?:complete(?:d)?|finish(?:ed)?)\b|"
    r'\b(?:incomplete|unfinished)\b|'
    r"\b(?:still|next|then|after that)\b[,:]?\s+(?:i'll|i will|we'll|we will|let me|i need|i must|i have to|need|must|have to|will)\b|"
    r'\b(?:but|however)\b' + _SENTENCE + r'{0,80}\b(?:remain|need|pending)\w*\b|'
    r'(?:尚未|还未|还没|没有|未能|无法|不能|并未|未)\s*(?:全部|完全|彻底)?\s*完成|'
    r'还(?:需要|需|要|得)|尚有|尚需|尚待|仍需|仍要|仍(?:然)?(?:打开|开着|显示|未)|还开着|接下来(?:还)?(?:需要|要|将)|但是' + _SENTENCE + r'{0,40}(?:未|还|待)|'
    r'\b(?:if|once|when|until|maybe|perhaps|probably|i think|i believe)\b' + _SENTENCE + r'{0,120}\b(?:done|complete(?:d)?|finished)\b|'
    r'(?:如果|假如|假设|一旦|等到|似乎|可能|应该)' + _SENTENCE + r'{0,80}完成', re.I)
_REPORTED = re.compile(
    r'\bfor example\s*[,：:]|'
    r'(?:^|\n)\s*(?:example|quote|示例|例如|引用|假设)\s*[:：]|(?:^|\n)\s*>|'
    r'\b(?:says?|said|reads?|typed|printed|label|message|text)\s*[:=]\s*(?:["\'“「]|\n)|'
    r'(?:显示|写着|文本是|内容是|说)\s*[:：]\s*(?:[“「"]|\n)', re.I)

_RULES = (
    ('short_completion', r'(?:all done|done|completed|finished|全部完成|已完成|完成了|任务完成)'),
    ('english_task', r'(?:the |this |your |requested )?task (?:is |has been |was )?'
     r'(?:(?:now|fully|successfully) )*(?:complete|completed|finished|done)(?: successfully| as requested)?'),
    ('english_first_person', r"(?:i(?: have|'ve)?|we(?: have|'ve)?) (?:(?:now|successfully) )*(?:completed|finished) "
     r'(?:the task|your task|this task|the requested task|all (?:the )?(?:requested|required) (?:steps|actions|changes|operations|tasks))'
     r'(?: successfully| as requested)?'),
    ('english_done', r"i(?: am|'m) (?:now )?done(?: with (?:the|this|your) task)?"),
    ('english_completed_task', r'(?:completed|finished) (?:the task|all (?:requested|required) (?:steps|actions|tasks))'
     r'(?: successfully| as requested)?'),
    ('english_all', r'all (?:the )?(?:requested|required) (?:steps|actions|changes|operations|tasks) '
     r'(?:are |have been |were )?(?:now |successfully )*(?:done|complete|completed|finished)(?: successfully)?'),
    ('chinese_first_person', r'(?:我|我们)?(?:(?:已经|已|现已)(?:全部|都)?(?:成功|顺利)?完成(?:了)?|(?:全部|都)?完成了)'
     r'(?:(?:你|您)?(?:所)?(?:要求|请求)的(?:所有|全部)?(?:任务|操作|步骤|修改)|(?:所有|全部|本次|这个|该)?任务|所有要求)?'),
    ('chinese_task', r'(?:任务|本次任务|该任务|所有任务|全部任务|所有要求|所有操作|全部操作|所要求的操作|请求的修改|要求的修改)'
     r'(?:(?:已经|已|现已|全部|均|都)){0,3}(?:成功|顺利)?(?:完成|完成了|执行完毕|处理完毕)'),
    ('chinese_as_requested', r'(?:我|我们)?(?:已经|已)按(?:照)?(?:你的|您的)?要求完成(?:了)?(?:任务|所有操作|全部操作|所有步骤)?'),
)
_RULES = tuple((name, re.compile(pattern, re.I)) for name, pattern in _RULES)


def completion_declaration(text, tool_calls=None, tool_names=()):
    """Return the matched explicit statement, or None; never invent a call."""
    if tool_calls is not None and not (isinstance(tool_calls, list) and not tool_calls):
        return None
    if not isinstance(text, str) or not text.strip() or len(text) > 200000:
        return None
    body = unicodedata.normalize('NFKC', text).strip().replace('’', "'")
    if _CALL_SYNTAX.search(body) or _UNRESOLVED.search(body) or _REPORTED.search(body):
        return None
    for name in tool_names:
        if re.search(r'\b'+re.escape(name)+r'\s*\(', body):
            return None
    # Do not classify quoted labels/examples as the assistant's declaration.
    # A marker preserves the surrounding boundaries instead of joining words.
    body = re.sub(r'"[^"]*"|“[^”]*”|「[^」]*」|(?<!\w)\'[^\']*\'(?!\w)',
                  ' QUOTED_TEXT ', body, flags=re.S)
    # Only complete standalone assertions qualify. Quoted, conditional,
    # future, uncertain, and subtask-only statements do not match these forms.
    for fragment in re.split(r'(?<=[.!?。!?])\s*|[\n,，;；]+', body):
        statement = fragment.strip()
        if '?' in statement:
            continue
        statement = re.sub(r'^(?:#{1,6}\s+|[-*]\s+)', '', statement)
        statement = statement.replace('**', '').replace('__', '')
        statement = re.sub(r'^(?:Action|Final(?: answer)?|Answer|最终答复|结果)\s*[:：]\s*', '', statement, flags=re.I)
        statement = statement.strip().rstrip('.!。').strip()
        # A trailing parenthetical note does not change the assertion itself.
        note = re.search(r'\s*[(（]([^()（）]{0,120})[)）]$', statement)
        if note and not re.search(r"\b(?:not|no|yet|pending|but|except|unless|still)\b|n't|未|没|尚|还|但|除", note.group(1), re.I):
            statement = statement[:note.start()].rstrip('.!。').strip()
        for name, pattern in _RULES:
            if pattern.fullmatch(statement):
                return {'rule': name, 'statement': statement, 'policy_version': POLICY['version']}
    return None
