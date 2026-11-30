"""Regressions use synthetic responses and local fake GUI functions only."""
import copy
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from PIL import Image
from jsonschema import Draft202012Validator

from harness2.config import HarnessConfig
from harness2.coordinate_runtime import install_image_coordinates
from harness2.prompt import CONTRACTS, render_prompt
from harness2.protocol import ProtocolError, ToolCall, decode_calls, encode
from harness2.tools import ToolGroup, validate
from test_retry_sequences import Provider, Backend, response, run


class FullContractAudit(unittest.TestCase):
    def test_active_canvas_bounds_match_native_schema_and_execution(self):
        for size in ((1920,1080),(1280,720)):
            group=ToolGroup('primitive',size)
            for name,args in [('click',{'x':size[0]-1,'y':size[1]-1}),
                              ('move',{'x':size[0]-1,'y':size[1]-1}),
                              ('drag',{'start':{'x':0,'y':0},'end':{'x':size[0]-1,'y':size[1]-1}})]:
                spec=next(t['function']['parameters'] for t in group.native_tools() if t['function']['name']==name)
                self.assertTrue(Draft202012Validator(spec).is_valid(args))
                group.compile(ToolCall(name,args),*size)
                bad=copy.deepcopy(args)
                (bad['end'] if name=='drag' else bad)['x']=size[0]
                self.assertFalse(Draft202012Validator(spec).is_valid(bad))
                with self.assertRaises(ProtocolError):group.compile(ToolCall(name,bad),*size)
        with self.assertRaisesRegex(ValueError,'canvas disagree'):
            ToolGroup('primitive',(1280,720)).compile(ToolCall('click',{'x':1,'y':2}),1920,1080)

    def test_real_loop_binds_prompt_and_registered_tools_to_canvas(self):
        for size in ('1920x1080','1280x720'):
            provider=Provider([response([ToolCall('finish',{'status':'done'})],'native_tool_calls')])
            with tempfile.TemporaryDirectory() as td:
                run(HarnessConfig('native_tool_calls','primitive',resolution=size),provider,Backend(),Path(td)/'episode')
            req=provider.inputs[0]
            schema=next(t['function']['parameters'] for t in req['tools'] if t['function']['name']=='click')
            width,height=map(int,size.split('x'))
            self.assertEqual(schema['properties']['x']['maximum'],width-1)
            self.assertEqual(schema['properties']['y']['maximum'],height-1)
            self.assertIn(json.dumps(ToolGroup('primitive',(width,height)).tools),req['messages'][0]['content'])

    def test_modifiers_are_action_specific_and_schema_matches_compiler(self):
        group=ToolGroup('unified_schema')
        spec=group.tools['computer_use']
        for text,expected in [('',True),('ctrl+shift',True),('win',True),('altleft+winright',True),('a',False),(' ',False),
                              ('+',False),('ctrl+',False),('not_a_key',False),('ctrl\n',False),('command',False),('option',False)]:
            args={'action':'scroll','pixels':-1,'text':text}
            self.assertEqual(Draft202012Validator(spec).is_valid(args),expected)
            if expected:group.compile(ToolCall('computer_use',args),1920,1080)
            else:
                with self.assertRaises(ProtocolError):group.compile(ToolCall('computer_use',args),1920,1080)
        group.compile(ToolCall('computer_use',{'action':'type','text':'command+arbitrary text'}),1920,1080)
        group.compile(ToolCall('computer_use',{'action':'key','keys':['+']}),1920,1080)

    def test_nonblank_code_is_in_schema_but_python_syntax_is_separate(self):
        group=ToolGroup('code_as_action')
        validator=Draft202012Validator(group.tools['execute_pyautogui_code'])
        for code in ('','  \n\t'):
            self.assertFalse(validator.is_valid({'code':code}))
            with self.assertRaises(ProtocolError):group.compile(ToolCall('execute_pyautogui_code',{'code':code}),1920,1080)
        self.assertTrue(validator.is_valid({'code':'return 1'}))
        with self.assertRaisesRegex(ProtocolError,'Python code syntax'):
            group.compile(ToolCall('execute_pyautogui_code',{'code':'return 1'}),1920,1080)

    def test_integral_json_numbers_compile_as_ints_without_rewriting_calls(self):
        group=ToolGroup('primitive',(1280,720))
        call=ToolCall('click',{'x':12.0,'y':34.0,'count':2.0})
        before=copy.deepcopy(call.to_dict())
        for fmt in ('text_json','xml_tool_call','native_tool_calls'):
            value=response([call],fmt)
            parsed=decode_calls(value.content,fmt,group.tools,value.tool_calls)
            plan=group.compile_calls(parsed,1280,720)[0]
            self.assertIn('click(18, 51, clicks=2,',plan.script)
            self.assertEqual(parsed[0].arguments,call.arguments)
            self.assertIs(type(parsed[0].arguments['x']),float)
        self.assertEqual(call.to_dict(),before)
        for bad in ('12',12.5,True):
            with self.assertRaises(ProtocolError):group.compile(ToolCall('click',{'x':bad,'y':34}),1280,720)

    def test_oversized_integer_is_format_error_with_three_attempts(self):
        call=ToolCall('computer_use',{'action':'left_click','coordinate':[10**400,1]})
        backend=Backend();provider=Provider([response([call],'text_json')]*3)
        with tempfile.TemporaryDirectory() as td:
            result=run(HarnessConfig(),provider,backend,Path(td)/'episode')
        self.assertEqual(result['terminal'],'format_retry_exhausted')
        self.assertEqual(result['protocol_errors'],3)
        self.assertFalse(backend.calls)

    def test_scroll_signature_accepts_actual_optional_library_arguments(self):
        # Signature from PyAutoGUI 0.9.54, checked against archived PyPI source.
        def scroll(clicks,x=None,y=None,logScreenshot=None,_pause=True): pass
        signature=inspect.signature(scroll)
        group=ToolGroup('code_as_action')
        for args,kwargs in [((-3,),{'_pause':False}),((-3,),{'logScreenshot':False}),((-3,12,34,False,False),{})]:
            signature.bind(*args,**kwargs)
            code='pyautogui.scroll('+','.join([repr(x) for x in args]+[k+'='+repr(v) for k,v in kwargs.items()])+')'
            group.compile(ToolCall('execute_pyautogui_code',{'code':code}),1920,1080)
        for code in ('pyautogui.scroll(1,2,3,4,5,6)','pyautogui.scroll(1,clicks=2)','pyautogui.scroll(amount=1)','pyautogui.scroll()'):
            with self.assertRaises(ProtocolError):group.compile(ToolCall('execute_pyautogui_code',{'code':code}),1920,1080)

    def test_saved_screenshots_match_returned_images_and_crop_dimensions(self):
        for size in ((1920,1080),(1280,720)):
            calls=[]
            def screenshot(imageFilename=None,region=None):
                calls.append((imageFilename,region))
                image=Image.new('RGB',(1920,1080) if region is None else tuple(region[2:]),'blue')
                if imageFilename is not None:image.save(imageFilename)
                return image
            gui=SimpleNamespace(screenshot=screenshot)
            install_image_coordinates(gui,*size)
            with tempfile.TemporaryDirectory() as td:
                for region in (None,(10,20,100,80)):
                    target=Path(td)/'image.png';image=gui.screenshot(str(target),region=region)
                    with Image.open(target) as saved:
                        self.assertEqual(image.size,size if region is None else (100,80))
                        self.assertEqual(saved.size,image.size)
                        self.assertEqual(saved.tobytes(),image.tobytes())
                    self.assertIsNone(calls[-1][0])

    def test_action_line_requested_in_prompt_but_not_required_by_parser(self):
        group=ToolGroup('unified_schema')
        for contract in ('text_json','xml_tool_call','native_tool_calls'):
            prompt=render_prompt(contract,group)
            self.assertIn('one Action: line with a short description of this decision',prompt)
            self.assertNotIn('optional',prompt.split('Action:')[1][:200])
        raw=encode(group.example(),'xml_tool_call').split('\n',1)[1]
        parsed=decode_calls(raw,'xml_tool_call',group.tools)
        group.compile_calls(parsed,1920,1080)
        with self.assertRaises(ProtocolError):group.compile(ToolCall('computer_use',{'coordinate':[1,2]}),1920,1080)

    def test_platform_keys_not_declared_as_working_ubuntu_keys(self):
        group=ToolGroup('primitive')
        enum=group.tools['press']['properties']['key']['enum']
        for key in ('command','option'):
            self.assertNotIn(key,enum)
            with self.assertRaises(ProtocolError):group.compile(ToolCall('press',{'key':key}),1920,1080)


if __name__=='__main__':unittest.main()
