"""Contract, context, coordinate and execution-boundary tests; no model scoring."""
import base64
from collections import Counter
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch
from PIL import Image
from harness2.config import HarnessConfig,matrix,FORMATS,TOOL_GROUPS
from harness2.protocol import ToolCall,ProtocolError,decode,encode
from harness2.tools import ToolGroup
from harness2.coordinate_runtime import install_image_coordinates
from harness2.history import Turn,build_messages,png_size,present_image
from harness2.prompt import render_prompt
from harness2.provider import ModelResponse,ChatCompletionProvider,ProviderError
from harness2.runner import run_episode
from harness2.backend import OSWorldBackend,RemoteOSWorldBackend,EnvironmentError


def png(color='white'):
    buf=io.BytesIO();Image.new('RGB',(1920,1080),color).save(buf,format='PNG');return buf.getvalue()

class Contracts(unittest.TestCase):
    def test_exact_matrix_and_coupling(self):
        # Formal matrix: 3 output contracts x 3 tools x 7 image/history pairings x 2 resolutions.
        configs=matrix();self.assertEqual(len({c.id for c in configs}),126)
        self.assertEqual({c.output_contract for c in configs},{'native_tool_calls','python_block','json_block'})
        pairs=Counter((c.image_count,c.history_policy) for c in configs)
        self.assertEqual(set(pairs),{(1,'full'),(5,'full'),(10,'full'),(1,'recent_k'),(5,'recent_k'),(10,'recent_k'),(1,'step_brief')})
        self.assertEqual(set(pairs.values()),{18})
        for prop,count in (('output_contract',42),('tool_set',42),('resolution',63)):
            self.assertEqual(set(Counter(getattr(c,prop) for c in configs).values()),{count})
        self.assertEqual(matrix('main126'),configs)
        legacy=matrix('legacy_contracts84')
        self.assertEqual(len(legacy),84);self.assertEqual({c.output_contract for c in legacy},{'text_json','xml_tool_call'})
        with self.assertRaises(ValueError): matrix('native126')
        for kwargs in ({'image_count':4},{'history_policy':'recent_k','image_count':5,'recent_k':1},
                       {'recent_k':5},{'output_contract':'code'},{'tool_set':'computer'},
                       {'history_policy':'step_brief','image_count':5},{'history_policy':'step_brief','image_count':10}):
            with self.assertRaises(ValueError): HarnessConfig(**kwargs)

    def test_all_combinations_compile(self):
        for config in matrix()+matrix('legacy_contracts84'):
            group=ToolGroup(config.tool_set);example=group.example()
            if config.output_contract=='native_tool_calls':
                call=decode(None,config.output_contract,group.tools,[encode(example,config.output_contract)])
            else: call=decode(encode(example,config.output_contract),config.output_contract,group.tools)
            plan=group.compile(call,*config.size)
            self.assertTrue(plan.script)
            self.assertEqual(call.arguments,example.arguments)

    def test_cross_format_rejected(self):
        group=ToolGroup('primitive');call=group.example()
        for source in ('text_json','xml_tool_call'):
            other='xml_tool_call' if source=='text_json' else 'text_json'
            with self.assertRaises(ProtocolError): decode(encode(call,source),other,group.tools)
            with self.assertRaises(ProtocolError): decode(encode(call,source),source,group.tools,[encode(call,'native_tool_calls')])
        with self.assertRaises(ProtocolError): decode(encode(call,'text_json'),'native_tool_calls',group.tools,[])
        with self.assertRaises(ProtocolError): decode('call("click",x=1,y=2)','text_json',group.tools)

    def test_xml_types_escapes_and_exact_shape(self):
        group=ToolGroup('primitive')
        for text in ('123','  123  ','a<&>b','\nleading\nand trailing\n'):
            call=ToolCall('type_text',{'text':text})
            parsed=decode(encode(call,'xml_tool_call'),'xml_tool_call',group.tools)
            self.assertEqual(parsed.arguments['text'],text)
        encoded=encode(group.example(),'xml_tool_call')
        self.assertEqual(decode('prefix\n'+encoded+'\nsuffix','xml_tool_call',group.tools).arguments,group.example().arguments)
        for bad in (encoded.replace('</function>','<parameter=x>2</parameter></function>'),
                    encoded.replace('<function=click>','<function=computer_use>'),
                    encoded.replace('<parameter=x>\n240','<parameter=x>\n"240"')):
            with self.assertRaises(ProtocolError):
                group.compile(decode(bad,'xml_tool_call',group.tools),1920,1080)

    def test_native_metadata_not_action_repair(self):
        call=encode(ToolCall('click',{'x':4,'y':5}),'native_tool_calls');call['index']=0
        self.assertEqual(decode('', 'native_tool_calls',tool_calls=[call]).arguments,{'x':4,'y':5})
        for changed in ({**call,'index':1},{**call,'unknown':'x'}):
            self.assertEqual(decode('', 'native_tool_calls', tool_calls=[changed]).arguments, {'x':4,'y':5})
        for changed in ({**call,'id':''},):
            with self.assertRaises(ProtocolError): decode('', 'native_tool_calls',tool_calls=[changed])
        with self.assertRaises(ProtocolError): decode('', 'native_tool_calls',tool_calls=[call,call])

    def test_unknown_args_and_invalid_code_rejected(self):
        for call in (ToolCall('click',{'x':True,'y':1}),ToolCall('click',{'x':1280,'y':0}),
                     ToolCall('click',{'x':1,'y':1,'code':'bad'})):
            with self.assertRaises(ProtocolError): ToolGroup('primitive').compile(call,1280,720)
        group=ToolGroup('code_as_action')
        for code in ('return 1','pyautogui.scroll(amount=4)','pyautogui.scroll()'):
            with self.assertRaises(ProtocolError): group.compile(ToolCall('execute_pyautogui_code',{'code':code}),1280,720)
        # Not executed locally, and not replaced by the deferred restricted-call grammar.
        plan=group.compile(ToolCall('execute_pyautogui_code',{'code':'import math\nfor i in range(2):\n    pyautogui.click(100+i,200)'}),1280,720)
        self.assertIsNone(plan.primitive_count);self.assertTrue(plan.model_code)

class Coordinates(unittest.TestCase):
    def test_pixel_and_unified_schema_endpoints(self):
        group=ToolGroup('primitive')
        self.assertIn('click(960, 540',group.compile(ToolCall('click',{'x':640,'y':360}),1280,720).script)
        unified=ToolGroup('unified_schema')
        self.assertIn('1919, 1079',unified.compile(ToolCall('computer_use',{'action':'left_click','coordinate':[999,999]}),1280,720).script)
        self.assertIn('clicks=3',unified.compile(ToolCall('computer_use',{'action':'triple_click','coordinate':[0,0]}),1920,1080).script)
        self.assertIn('hscroll(3)',unified.compile(ToolCall('computer_use',{'action':'hscroll','pixels':3}),1280,720).script)

    def test_code_as_action_mapping_expressions_nested_calls_and_reads(self):
        events=[];gui=SimpleNamespace()
        def click(x=None,y=None): events.append(('click',x,y))
        def doubleClick(x=None,y=None): gui.click(x,y);gui.click(x,y)
        def moveRel(xOffset=0,yOffset=0): events.append(('move',xOffset,yOffset))
        def position(x=None,y=None): return (960 if x is None else x,540 if y is None else y)
        def size(): return (1920,1080)
        gui.click=click;gui.doubleClick=doubleClick;gui.moveRel=moveRel;gui.position=position;gui.size=size
        install_image_coordinates(gui,1280,720)
        gui.doubleClick(640,360);gui.click((100,200));gui.moveRel(-10,20)
        self.assertEqual(events,[('click',960,540),('click',960,540),('click',150,300),('move',-15,30)])
        self.assertEqual(gui.position(),(640,360));self.assertEqual(gui.size(),(1280,720))

class Context(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image=png();cls.turns=[]
        for n in range(1,13):
            call=ToolCall('type_text',{'text':f'private_parameter_{n:02d}'},call_id=f'call_{n}')
            msg={'role':'assistant','content':'','tool_calls':[encode(call,'native_tool_calls')], 'reasoning_content':f'reasoning_{n:02d}'}
            cls.turns.append(Turn(n,f'OLD_INPUT_LEAK_{n}',cls.image,'',f'reasoning_{n:02d}',call,{'status':'executor_returned'},msg,('type',)))

    def test_recent_window_has_no_old_receipts_or_arguments(self):
        for size in (1,5,10):
            config=HarnessConfig('native_tool_calls','primitive',size,'recent_k','1280x720')
            messages,_=build_messages(config,'system','task',self.turns,self.image)
            raw=json.dumps(messages)
            self.assertNotIn('OLD_INPUT_LEAK',raw)
            for n in range(1,13): self.assertEqual(f'private_parameter_{n:02d}' in raw,n>12-size)
            assistants=[m for m in messages if m['role']=='assistant'];receipts=[m for m in messages if m['role']=='tool']
            self.assertEqual(len(assistants),size);self.assertEqual(len(receipts),size)
            self.assertEqual([m['tool_calls'][0]['id'] for m in assistants],[m['tool_call_id'] for m in receipts])
            images=[b for m in messages if isinstance(m['content'],list) for b in m['content'] if b['type']=='image_url']
            self.assertEqual(len(images),size)
            self.assertTrue(all(png_size(base64.b64decode(b['image_url']['url'].split(',')[1]))==(1280,720) for b in images))

    def test_image_counts_are_earlier_images_plus_current(self):
        # 1 = current only; 5 = 4 earlier + current; 10 = 9 earlier + current.
        self.assertEqual(sorted({c.image_count for c in matrix()}),[1,5,10])
        colors=[(n,n,n) for n in range(1,13)]
        turns=[Turn(n,'',png(colors[n-1]),'',None,None,{'status':'executor_returned'},{},('type',)) for n in range(1,13)]
        current=png('red')
        for history in ('full','recent_k'):
            for count,earlier in ((1,0),(5,4),(10,9)):
                self.assertEqual(HarnessConfig(image_count=count,history_policy='recent_k').recent_k,count)
                messages,_=build_messages(HarnessConfig(image_count=count,history_policy=history),'system','task',turns,current)
                blocks=[b for m in messages if isinstance(m['content'],list) for b in m['content'] if b['type']=='image_url']
                self.assertEqual(len(blocks),earlier+1)
                seen=[Image.open(io.BytesIO(base64.b64decode(b['image_url']['url'].split(',')[1]))).getpixel((0,0)) for b in blocks]
                self.assertEqual(seen,colors[12-earlier:]+[(255,0,0)])

    def test_chronological_layout_and_placeholders(self):
        turns=[Turn(n,'',png((n,n,n)),f'Action: step {n}\n{{}}',None,None,{'status':'executor_returned'},
                    {'role':'assistant','content':f'Action: step {n}','reasoning_content':f'r{n}'},('click',),[],f'step {n}')
               for n in range(1,8)]
        def layout(config, replay='provider_fields'):
            messages,_=build_messages(config,'SYS','TASK',turns,png('red'),replay)
            rows=[]
            for m in messages:
                if isinstance(m['content'],str): rows.append((m['role'],m['content']))
                else:
                    for b in m['content']:
                        if b['type']=='text': rows.append((m['role'],b['text']))
                        else: rows.append((m['role'],Image.open(io.BytesIO(base64.b64decode(b['image_url']['url'].split(',')[1]))).getpixel((0,0))))
            return messages,rows
        omitted='[This screenshot has been omitted.]'
        # recent_k K=5 at decision 8: D3..D7 retained, S3 omitted, S4..S7 + current shown.
        messages,rows=layout(HarnessConfig('text_json','primitive',5,'recent_k'))
        self.assertEqual(rows[0],('system','SYS'))
        self.assertEqual(rows[1],('user','TASK\n\nPrevious operations:\nStep 1: step 1\nStep 2: step 2'))
        self.assertEqual(rows[2:],[('user',omitted),('assistant','Action: step 3'),('user',(4,4,4)),('assistant','Action: step 4'),
            ('user',(5,5,5)),('assistant','Action: step 5'),('user',(6,6,6)),('assistant','Action: step 6'),
            ('user',(7,7,7)),('assistant','Action: step 7'),('user',(255,0,0))])
        self.assertEqual([m['role'] for m in messages],['system']+['user','assistant']*5+['user'])
        self.assertTrue(all(m.get('reasoning_content') for m in messages if m['role']=='assistant'))
        # full keeps every decision; older screenshot positions hold the placeholder.
        _,rows=layout(HarnessConfig('text_json','primitive',5,'full'))
        self.assertEqual([r for r in rows if r[0]=='user' and r[1]==omitted],[('user',omitted)]*3)
        self.assertEqual(rows[1],('user','TASK'))
        # step_brief: one user message with the task, every step's description, and the current image.
        messages,rows=layout(HarnessConfig('text_json','primitive',1,'step_brief'))
        self.assertEqual(len(messages),2)
        self.assertEqual(rows[1][1],'TASK\n\nPrevious operations:\n'+'\n'.join(f'Step {n}: step {n}' for n in range(1,8)))
        self.assertEqual(rows[2],('user',(255,0,0)))
        # Reasoning replay can be omitted (e.g. GPT/Claude) without touching content.
        messages,_=layout(HarnessConfig('text_json','primitive',5,'full'),'omit')
        assistants=[m for m in messages if m['role']=='assistant']
        self.assertTrue(assistants and not any('reasoning_content' in m for m in assistants))
        with self.assertRaises(ValueError): build_messages(HarnessConfig(),'S','T',turns,png(),'drop')

    def test_early_decisions_show_every_available_screenshot(self):
        # Fewer earlier screenshots than the budget: all of them are images.
        for count in (1,5,10):
            for earlier in range(0,12):
                turns=[Turn(n,'',png((n,n,n)),'',None,None,{'status':'executor_returned'},{},('type',)) for n in range(1,earlier+1)]
                for history in ('full','recent_k'):
                    messages,_=build_messages(HarnessConfig(image_count=count,history_policy=history),'S','T',turns,png('red'))
                    images=[b for m in messages if isinstance(m['content'],list) for b in m['content'] if b['type']=='image_url']
                    self.assertEqual(len(images),min(count,earlier+1),(count,earlier,history))

    def test_lease_is_renewed_before_each_model_request(self):
        from test_retry_sequences import Backend, Provider, response, run
        from harness2.provider import ModelResponse
        class Leased(Backend):
            def __init__(self): super().__init__(); self.heartbeats=0
            def heartbeat(self): self.heartbeats+=1
        backend=Leased()
        provider=Provider([ModelResponse('bad'),response([ToolCall('click',{'x':1,'y':2})],'text_json'),ModelResponse('Task completed.')])
        with tempfile.TemporaryDirectory() as t:
            run(HarnessConfig('text_json',tool_set='primitive',pause_seconds=0),provider,backend,Path(t)/'e')
        self.assertEqual(backend.heartbeats,len(provider.inputs))

    def test_context_overflow_is_graded_like_budget_exhaustion(self):
        from test_retry_sequences import Backend, Provider, response, run
        backend=Backend()
        overflow=ProviderError('provider HTTP status 400',[{'http_status':400,'error_body':'maximum context length'}],context_overflow=True)
        provider=Provider([response([ToolCall('click',{'x':1,'y':2})],'text_json'),overflow])
        with tempfile.TemporaryDirectory() as t:
            result=run(HarnessConfig('text_json',tool_set='primitive',pause_seconds=0),provider,backend,Path(t)/'e')
            self.assertTrue(json.loads((Path(t)/'e/decision_002/format_attempt_01/provider_error.json').read_text())['context_overflow'])
        self.assertEqual((result['status'],result['score_source'],result['terminal']),('scored','osworld_grader','context_exhausted'))
        self.assertEqual((len(backend.calls),backend.grades),(1,1))
        # Overflow on the first decision has no history to outgrow: unscored.
        backend=Backend()
        with tempfile.TemporaryDirectory() as t:
            result=run(HarnessConfig(tool_set='primitive',pause_seconds=0),Provider([overflow]),backend,Path(t)/'e')
        self.assertEqual((result['status'],result['score'],backend.grades),('provider_error',None,0))
        from harness2.provider import CONTEXT_OVERFLOW
        for body,expected in (("This model's maximum context length is 131072 tokens",True),('prompt is too long: 210000 tokens',True),
                              ('Image exceeds the maximum allowed size',False),('max_tokens: 16384 > 8192, the maximum output',False)):
            self.assertEqual(bool(CONTEXT_OVERFLOW.search(body)),expected,body)
        # Any other provider error stays unscored.
        backend=Backend()
        with tempfile.TemporaryDirectory() as t:
            result=run(HarnessConfig(tool_set='primitive',pause_seconds=0),Provider([ProviderError('provider HTTP status 400')]),backend,Path(t)/'e')
        self.assertEqual((result['status'],result['score'],backend.grades),('provider_error',None,0))

    def test_action_descriptions_come_from_model_action_lines(self):
        from harness2.history import action_description, operation_line
        self.assertEqual(action_description('Action: Click the Save button\n{"tool":"click"}','text_json'),'Click the Save button')
        self.assertEqual(action_description('Action: Open File menu\nAction:  Choose   Save ','native_tool_calls'),'Open File menu; Choose Save')
        xml=('Action: Type the name\n<tool_call>\n<function=type_text>\n<parameter=text>\nAction: not a description\n'
             '</parameter>\n</function>\n</tool_call>')
        self.assertEqual(action_description(xml,'xml_tool_call'),'Type the name')
        self.assertEqual(action_description('{"tool":"click"}','text_json'),'')
        for text in ('**Action:** Click the Save button','Action: **Click the Save button**','- Action: Click the Save button',
                     '### Action: Click the Save button','action: Click the Save button'):
            self.assertEqual(action_description(text,'text_json'),'Click the Save button',text)
        self.assertEqual(action_description('Action：点击保存','native_tool_calls'),'点击保存')
        self.assertEqual(action_description('The action: was fine','text_json'),'The action: was fine')  # first-sentence fallback
        self.assertEqual(len(action_description('Action: '+'x'*900,'text_json')),300)
        turn=Turn(4,'',png(),'',None,None,{},{},('click','type'))
        self.assertEqual(operation_line(turn),'Step 4: (no description) click, type')

    def test_first_sentence_fallback_and_sources(self):
        from harness2.history import describe_decision
        cases=[("I'll open Chrome's privacy settings and enable the Do Not Track option.\n\n",'native_tool_calls',
                "I'll open Chrome's privacy settings and enable the Do Not Track option.",'first_sentence'),
               ('First I open the menu. Then I click Save.','native_tool_calls','First I open the menu.','first_sentence'),
               ('Action: Click Save\nI am clicking.','native_tool_calls','Click Save','action_line'),
               ('Next I click.\n{"tool":"click","arguments":{"x":1,"y":2}}','text_json','Next I click.','first_sentence'),
               ('{"tool":"click","arguments":{"x":1,"y":2}}','text_json','',''),
               ('```json\n{"tool":"click"}\n```','text_json','',''),
               ('Opening it. <tool_call>\n<function=click>\n</function>\n</tool_call>','xml_tool_call','Opening it.','first_sentence'),
               ('','native_tool_calls','',''),(None,'native_tool_calls','','')]
        for content,contract,text,source in cases:
            self.assertEqual(describe_decision(content,contract),{'description':text,'source':source},content)

    def test_calls_render_without_positions(self):
        from harness2.history import operation_line
        def line(calls,cats=('click',)): return operation_line(Turn(3,'',png(),'',None,None,{},{},cats,calls,''))
        self.assertEqual(line([ToolCall('type_text',{'text':'chrome://settings/privacy'})],('type',)),'Step 3: type_text "chrome://settings/privacy"')
        self.assertEqual(line([ToolCall('hotkey',{'keys':['ctrl','s']}),ToolCall('press',{'key':'enter'})],('key',)),'Step 3: hotkey ctrl+s; press enter')
        self.assertEqual(line([ToolCall('click',{'x':640,'y':360,'button':'right','count':2})]),'Step 3: click button=right count=2')
        self.assertEqual(line([ToolCall('drag',{'start':{'x':1,'y':2},'end':{'x':3,'y':4}})],('drag',)),'Step 3: drag')
        self.assertEqual(line([ToolCall('computer_use',{'action':'left_click','coordinate':[640,360],'text':'ctrl'})]),'Step 3: left_click modifiers=ctrl')
        self.assertEqual(line([ToolCall('computer_use',{'action':'type','text':'hello'})],('type',)),'Step 3: type "hello"')
        self.assertEqual(line([ToolCall('execute_pyautogui_code',{'code':'pyautogui.click(640,360)'})],('click','type')),'Step 3: pyautogui code (click, type)')
        self.assertEqual(line([ToolCall('type_text',{'text':'x'*100})],('type',)),'Step 3: type_text "'+'x'*80+'…"')
        for calls in ([ToolCall('click',{'x':640,'y':360})],[ToolCall('computer_use',{'action':'mouse_move','coordinate':[640,360]})]):
            self.assertNotIn('640',line(calls)); self.assertNotIn('360',line(calls))
        self.assertEqual(operation_line(Turn(4,'',png(),'',None,None,{},{},('click',),[],'Click the Save button')),'Step 4: Click the Save button')

    def test_brief_all_steps_no_parameters_or_fake_success(self):
        config=HarnessConfig('native_tool_calls','primitive',1,'step_brief')
        messages,_=build_messages(config,'system','task',self.turns,self.image)
        raw=json.dumps(messages)
        self.assertNotIn('private_parameter',raw);self.assertNotIn('reasoning_',raw)
        self.assertNotIn('success',raw);self.assertNotIn('tool_calls',raw)
        for n in range(1,13): self.assertIn(f'Step {n}: (no description) type',raw)

    def test_prompt_context_invariance_and_canvas_specific_tool_bounds(self):
        configs=matrix()+matrix('legacy_contracts84')
        for f in {c.output_contract for c in configs}:
            for t in TOOL_GROUPS:
                by_size=[]
                for size in ('1920x1080','1280x720'):
                    prompts={render_prompt(c.output_contract,ToolGroup(c.tool_set,c.size)) for c in configs
                             if c.output_contract==f and c.tool_set==t and c.resolution==size}
                    self.assertEqual(len(prompts),1)
                    self.assertNotIn('retention',next(iter(prompts)))
                    by_size.append(next(iter(prompts)))
                self.assertEqual(by_size[0]==by_size[1],t=='unified_schema')

    def test_one_shared_system_prompt_and_contract_examples_decode(self):
        from harness2.prompt import COMMON
        from harness2.protocol import decode_calls
        for f in ('native_tool_calls','python_block','json_block'):
            for t in TOOL_GROUPS:
                group=ToolGroup(t,(1280,720)); text=render_prompt(f,group)
                self.assertTrue(text.startswith(COMMON))
                if f!='native_tool_calls':
                    example=text.split('Example tool call:\n',1)[1]
                    self.assertEqual([c.arguments for c in decode_calls(example,f,group.tools)],[group.example().arguments])

class Loop(unittest.TestCase):
    def test_environment_waits_precede_fresh_observation_and_grading(self):
        events=[]
        env=SimpleNamespace(reset=lambda **kw:events.append('reset') or {'screenshot':png()},
            _get_obs=lambda:events.append('observe') or {'screenshot':png('blue')},
            evaluate=lambda:events.append('grade') or .5)
        backend=OSWorldBackend(env)
        with patch('harness2.backend.time.sleep',side_effect=lambda n:events.append(('wait',n))):
            self.assertEqual(backend.reset({}),png('blue'))
            self.assertEqual(backend.evaluate(),.5)
        self.assertEqual(events,['reset',('wait',60),'observe',('wait',20),'grade'])
        events.clear()
        remote=RemoteOSWorldBackend('http://fixture')
        def post(path,body):
            events.append(path)
            if path=='/server/create':data={'service_id':'fixture'}
            elif path.startswith('/server/evaluate'):data={'code':0,'data':{'score':.5}}
            else:data={'code':0}
            return SimpleNamespace(json=lambda:data,content=png('blue'))
        remote._post=post
        with patch('harness2.backend.time.sleep',side_effect=lambda n:events.append(('wait',n))):
            self.assertEqual(remote.reset({}),png('blue'))
            self.assertEqual(remote.evaluate(),.5)
        remote.close()
        self.assertEqual(events,['/server/create','/leases/fixture/heartbeat','/server/init_env/fixture',('wait',60),
            '/server/execute/fixture',('wait',20),'/server/evaluate/fixture','/leases/fixture/release'])
        self.assertEqual(remote.last_evaluation,{'code':0,'data':{'score':.5}})

    def test_missing_remote_score_is_not_zero(self):
        backend=RemoteOSWorldBackend('http://fixture',grade_wait_seconds=0);backend.service_id='fixture';backend.heartbeat=lambda:None
        backend._post=lambda *args:SimpleNamespace(json=lambda:{'code':0,'data':{}})
        with self.assertRaises(EnvironmentError): backend.evaluate()

    def test_interrupt_is_unscored_and_closes_owned_environment(self):
        class Provider:
            def payload(self,messages,tools=None):return {'messages':messages}
            def complete(self,messages,tools=None):raise KeyboardInterrupt()
        class Backend:
            closed=False
            def reset(self,task):return png()
            def evaluate(self):raise AssertionError('interrupted task must not be graded')
            def close(self):self.closed=True
        backend=Backend()
        with tempfile.TemporaryDirectory() as td:
            result=run_episode(HarnessConfig(),{'id':'fixture','instruction':'fixture'},Provider(),backend,Path(td)/'episode')
        self.assertEqual(result['status'],'interrupted');self.assertIsNone(result['score']);self.assertTrue(backend.closed)

class Transport(unittest.TestCase):
    def test_retries_rebuild_request_after_real_proxy_mutation(self):
        requests=[];routed=[]
        proxy=urllib.request.ProxyHandler({'http':'http://proxy.invalid:8080','https':'http://proxy.invalid:8080'})
        value={'model':'fixture','choices':[{'message':{'role':'assistant','content':'OK'},'finish_reason':'stop'}]}
        class Response:
            status=200
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self,limit):return json.dumps(value).encode()
        def urlopen(request,timeout):
            requests.append(request)
            self.assertEqual(timeout,180)
            self.assertEqual(request.get_method(),'POST')
            self.assertEqual(request.type,'https')
            self.assertIsNone(request._tunnel_host)
            proxy.proxy_open(request,'http://proxy.invalid:8080',request.type)
            routed.append((request.type,request.selector,request._tunnel_host))
            if len(requests)<3:raise TimeoutError('simulated transport timeout after proxy processing')
            return Response()
        with patch.dict('os.environ',{'FIXTURE_API_KEY':'fixture-only'}), \
             patch('urllib.request.proxy_bypass',return_value=False), \
             patch('urllib.request.urlopen',side_effect=urlopen),patch('harness2.provider.time.sleep'):
            response=ChatCompletionProvider('fixture','https://fixture.invalid/v1','FIXTURE_API_KEY').complete([{'role':'user','content':'OK'}])
        self.assertEqual(len({id(r) for r in requests}),3)
        self.assertEqual(len({r.data for r in requests}),1)
        self.assertEqual({r.get_header('Authorization') for r in requests},{'Bearer fixture-only'})
        self.assertEqual(routed,[('https','/v1/chat/completions','fixture.invalid')]*3)
        self.assertEqual(response.attempts,3)
        self.assertEqual([a['status'] for a in response.transport_attempts],['transport_or_json_error','transport_or_json_error','received'])

    def test_405_remains_terminal_and_has_attempt_evidence(self):
        error=urllib.error.HTTPError('https://fixture.invalid/v1/chat/completions',405,'Method Not Allowed',{},None)
        with patch.dict('os.environ',{'FIXTURE_API_KEY':'fixture-only'}), \
             patch('urllib.request.urlopen',side_effect=error) as opened:
            with self.assertRaises(ProviderError) as context:
                ChatCompletionProvider('fixture','https://fixture.invalid/v1','FIXTURE_API_KEY').complete([])
        self.assertEqual(opened.call_count,1)
        self.assertEqual(context.exception.transport_attempts[0]['http_status'],405)

if __name__=='__main__':unittest.main()
