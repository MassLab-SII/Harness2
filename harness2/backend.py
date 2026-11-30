import time
import math
import uuid
from .history import validate_screenshot


class EnvironmentError(RuntimeError):
    def __init__(self, message, phase='', receipt=None):
        super().__init__(message)
        self.phase = phase
        self.receipt = receipt


def lease_confirmed(value, service_id, expected_state):
    """The lease API uses ok/lease; server actions use code/data.

    Match the actual lease identity and state when present. Retain the older
    explicit code=0 acknowledgement, but never default missing flags to success
    or accept contradictory acknowledgements.
    """
    if not isinstance(value, dict) or value.get('error'):
        return False
    if 'code' in value and (type(value['code']) not in (int, float) or value['code'] != 0):
        return False
    if 'ok' in value and value['ok'] is not True:
        return False
    if 'lease' in value:
        lease = value['lease']
        if (not isinstance(lease, dict) or lease.get('manager_id') != service_id
                or lease.get('state') != expected_state):
            return False
    if value.get('ok') is True:
        return 'lease' in value
    return 'code' in value and value['code'] == 0


def observation_policy(setup_wait_seconds, grade_wait_seconds):
    for value in (setup_wait_seconds, grade_wait_seconds):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError('environment waits must be finite and nonnegative')
    return {'setup_wait_seconds': setup_wait_seconds, 'grade_wait_seconds': grade_wait_seconds,
            'refresh_after_protocol_error': False,
            'setup_max_attempts': 3, 'setup_retry_delays': [10, 30]}


class OSWorldBackend:
    """Use an existing DesktopEnv controller. Never allocates a VM on import."""
    def __init__(self, env, pause_seconds=1, setup_wait_seconds=60, grade_wait_seconds=20):
        self.env = env
        self.pause_seconds = pause_seconds
        self.last_observation = None
        self.runtime_controls = observation_policy(setup_wait_seconds, grade_wait_seconds)
        self.last_evaluation = None

    def reset(self, task):
        self.setup_attempts = []
        for attempt in range(3):
            try:
                self.last_observation = self.env.reset(task_config=task)
                time.sleep(self.runtime_controls['setup_wait_seconds'])
                return self.observe()
            except Exception as exc:
                self.setup_attempts.append({'attempt': attempt+1, 'error_type': type(exc).__name__})
                if attempt == 2:
                    raise EnvironmentError('local setup failed after three attempts', 'setup', self.setup_attempts) from None
                time.sleep(self.runtime_controls['setup_retry_delays'][attempt])

    def observe(self):
        self.last_observation = self.env._get_obs()
        return self._image()

    def _image(self):
        image = self.last_observation.get("screenshot") if isinstance(self.last_observation, dict) else None
        try: validate_screenshot(image)
        except ValueError:
            raise EnvironmentError('local screenshot is invalid or not 1920x1080', 'observe', {'invalid_screenshot': True}) from None
        return image

    def execute(self, plan):
        receipt = {"status": "ok", "terminal": plan.terminal,
                   "primitive_count": 1 if plan.terminal else plan.primitive_count,
                   "execution_response": None}
        if plan.terminal:
            observation, reward, done, info = self.env.step(plan.terminal, pause=self.pause_seconds)
            self.last_observation = observation
            receipt['execution_response'] = {'reward': reward, 'done': done, 'info': info}
        else:
            if plan.script:
                self.env.is_environment_used = True
                self.env._step_no += 1
                self.env.action_history.append(plan.script)
                # Keep the actual controller outcome for success and later observation failure.
                result = self.env.controller.run_python_script(plan.script)
                receipt['execution_response'] = result
                if not isinstance(result, dict):
                    raise EnvironmentError("controller returned no execution receipt", 'execute', result)
                if result.get("status") not in ("success", "ok") or result.get("returncode", result.get("return_code", 0)) != 0:
                    raise EnvironmentError("controller execution failed; side effects may have partially occurred", 'execute', result)
            time.sleep(plan.wait_seconds + self.pause_seconds)
        try:
            image = self._image() if plan.terminal else self.observe()
        except Exception as exc:
            detail = getattr(exc, 'receipt', None)
            if detail is None: detail = {'error_type': type(exc).__name__}
            raise EnvironmentError('observation failed after execution', 'observe_after_execution',
                                   {'execution': receipt, 'observation_error': detail}) from None
        return image, receipt

    def evaluate(self):
        time.sleep(self.runtime_controls['grade_wait_seconds'])
        self.last_evaluation = self.env.evaluate()
        return self.last_evaluation

    def close(self):
        self.env.close()


class RemoteOSWorldBackend:
    """Existing OSWorld manager API, owning only the session created for this run.

    Creation/setup may retry before any model action. Ambiguous allocations
    retain unique tags and a short requested lease. GUI actions never replay.
    """
    def __init__(self, manager_url, pause_seconds=1, timeout=600, job_id='harness2', session_record=None, trust_env=True,
                 setup_wait_seconds=60, grade_wait_seconds=20):
        import requests
        self.client=requests.Session();self.client.trust_env=trust_env
        self.manager_url=manager_url.rstrip('/');self.pause_seconds=pause_seconds
        self.timeout=timeout;self.job_id=job_id;self.service_id=None
        self.session_record=session_record;self.last_renewal=0
        self.runtime_controls=observation_policy(setup_wait_seconds,grade_wait_seconds)
        self.last_evaluation=None
        self.setup_attempts=[];self.allocation_tag=uuid.uuid4().hex
        self.runtime_controls.update(allocation_lease_ttl_seconds=600, active_lease_ttl_seconds=7200)

    def _record(self,status):
        if self.session_record:
            from .runner import write_json
            from pathlib import Path
            write_json(Path(self.session_record),{'service_id':self.service_id,'status':status,
                       'manager_url':self.manager_url,'job_id':self.job_id,'updated_at':time.time(),
                       'allocation_tag':self.allocation_tag,'setup_attempts':self.setup_attempts})

    def _post(self,path,body):
        response=None
        try:
            response=self.client.post(self.manager_url+path,json=body,timeout=(10,self.timeout))
            response.raise_for_status()
        except Exception as exc:
            raise EnvironmentError('manager request failed: '+type(exc).__name__, path,
                {'path':path,'http_status':getattr(response,'status_code',None),'error_type':type(exc).__name__}) from None
        return response

    def _json(self,path,body):
        response=self._post(path,body)
        try: value=response.json()
        except (ValueError,TypeError):
            raise EnvironmentError('manager returned malformed JSON',path,
                {'path':path,'http_status':getattr(response,'status_code',None)}) from None
        if not isinstance(value,dict):
            raise EnvironmentError('manager returned a non-object envelope',path)
        return value

    def _release(self):
        value=self._json('/leases/'+self.service_id+'/release',{})
        if not lease_confirmed(value, self.service_id, 'released'):
            raise EnvironmentError('manager release failed or omitted confirmation','release',value)
        self._record('released');self.service_id=None

    def reset(self,task):
        if self.service_id: raise EnvironmentError('session already owned')
        for attempt in range(1,4):
            phase='create'
            record={'attempt':attempt,'job_id':f'{self.job_id}-{self.allocation_tag}-{attempt}',
                    'status':'creating','allocation_lease_ttl_seconds':600}
            self.setup_attempts.append(record);self._record('creating')
            try:
                value=self._json('/server/create',{'job_id':record['job_id'],'lease_ttl_seconds':600})
                nested=value.get('data') if isinstance(value.get('data'),dict) else {}
                service=value.get('service_id') or nested.get('service_id') or nested.get('server_id') or nested.get('id')
                if isinstance(service,str) and service:
                    self.service_id=service;record['service_id']=service;self._record('allocated')
                if value.get('code',0)!=0 or not self.service_id:
                    raise EnvironmentError('manager allocation failed or omitted session ID','create')
                phase='lease_renewal'
                renewed=self._json('/leases/'+self.service_id+'/heartbeat',{'lease_ttl_seconds':7200})
                if not lease_confirmed(renewed, self.service_id, 'active'): raise EnvironmentError('lease renewal failed or omitted confirmation',phase,renewed)
                self.last_renewal=time.monotonic()
                phase='init_env'
                result=self._json('/server/init_env/'+self.service_id,task)
                if result.get('code')!=0: raise EnvironmentError('remote task setup failed',phase)
                phase='observe_after_setup';self._record('settling')
                time.sleep(self.runtime_controls['setup_wait_seconds'])
                image=self.observe()
                record['status']='ready';self._record('ready')
                return image
            except (EnvironmentError,ValueError) as exc:
                record.update(status='failed',phase=phase,error_type=type(exc).__name__,
                              request_detail=getattr(exc,'receipt',None))
                if self.service_id:
                    try: self._release()
                    except EnvironmentError:
                        record['cleanup']='release_unconfirmed';self._record('cleanup_failed')
                        raise
                    record['cleanup']='released_known_session'
                else:
                    record['cleanup']='no_known_session_id'
                    record['allocation_outcome']='unknown'
                self._record('setup_attempt_failed')
                if attempt==3:
                    raise EnvironmentError('remote setup failed after three attempts',phase,self.setup_attempts) from None
                self._record('waiting_before_setup_retry')
                time.sleep(self.runtime_controls['setup_retry_delays'][attempt-1])

    def heartbeat(self):
        if self.service_id and time.monotonic()-self.last_renewal>300:
            value=self._json('/leases/'+self.service_id+'/heartbeat',{'lease_ttl_seconds':7200})
            if not lease_confirmed(value, self.service_id, 'active'): raise EnvironmentError('lease renewal failed or omitted confirmation','heartbeat',value)
            self.last_renewal=time.monotonic();self._record('ready')

    def observe(self):
        self.heartbeat()
        response=self._post('/server/execute/'+self.service_id,{'action':'screenshot'})
        image=response.content
        try: validate_screenshot(image)
        except ValueError:
            raise EnvironmentError('remote screenshot is not valid PNG','observe',{'invalid_screenshot':True}) from None
        return image

    def execute(self,plan):
        self.heartbeat()
        receipt={'status':'observed','execution_response':None,'terminal':plan.terminal,
                 'primitive_count':plan.primitive_count,'static_gui_call_count':plan.static_gui_call_count}
        if plan.script or plan.terminal:
            result=self._json('/server/execute/'+self.service_id,{'action':plan.terminal or plan.script})
            receipt['execution_response']=result
            if result.get('code')!=0 or not isinstance(result.get('data'),dict):
                raise EnvironmentError('remote executor returned an error or invalid envelope','execute',receipt)
            data=result['data']
            # Inspect explicit execution failures, without interpreting an empty
            # OSWorld info object as proof that a GUI operation succeeded.
            for detail in (data, data.get('info')):
                if not isinstance(detail,dict): continue
                if (detail.get('error') or detail.get('status') in ('error','failed','failure')
                    or any(detail.get(k,0)!=0 for k in ('returncode','return_code','exit_code'))):
                    raise EnvironmentError('remote executor reported execution failure','execute',receipt)
            receipt['status']='executor_returned'
            # Preserve the actual remote result; an empty info object is not
            # proof that the requested GUI effect succeeded.
        time.sleep(plan.wait_seconds+self.pause_seconds)
        try: image=self.observe()
        except EnvironmentError as exc:
            raise EnvironmentError('observation failed after execution','observe_after_execution',
                                   {'execution':receipt,'observation_error':exc.receipt}) from None
        return image,receipt

    def evaluate(self):
        self.heartbeat()
        time.sleep(self.runtime_controls['grade_wait_seconds'])
        value=self._json('/server/evaluate/'+self.service_id,{'evaluator':{}})
        self.last_evaluation=value
        if value.get('code')!=0 or not isinstance(value.get('data'),dict):
            raise EnvironmentError('remote grader failed')
        data=value['data']
        for name in ('result','score','reward'):
            if name in data:
                result=data[name]
                if type(result) not in (int,float): raise EnvironmentError('grader returned nonnumeric score')
                return result
        raise EnvironmentError('grader did not return a score')

    def close(self):
        try:
            if self.service_id: self._release()
        except EnvironmentError:
            # A failed close must leave durable ownership state. The runner
            # saves the exact exception receipt in cleanup_error.json.
            self._record('cleanup_failed')
            raise
        finally: self.client.close()
