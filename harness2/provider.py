"""Transport preserves all action envelopes; the selected decoder enforces format."""
from dataclasses import asdict, dataclass, field
import json
import http.client
import re
import os
import time
import urllib.error
import urllib.request

TRANSPORT_RETRY_DELAYS_SECONDS = (2, 6)

class ProviderError(RuntimeError):
    def __init__(self, message, transport_attempts=None, raw_response_bytes=None, context_overflow=False):
        super().__init__(message)
        self.transport_attempts = list(transport_attempts or [])
        self.raw_response_bytes = raw_response_bytes
        self.context_overflow = context_overflow

# Provider wording for a request whose input exceeds the model context window.
# Only non-retried 4xx replies are classified; anything else stays an error.
CONTEXT_OVERFLOW = re.compile(
    r'context[ _-]?(?:length|window)|maximum context|max(?:imum)?[ _-]?(?:input|prompt)[ _-]?(?:tokens|length)|'
    r'prompt is too long|input is too long|(?:input|prompt)[ _-]?(?:length|tokens?)[ _-]?(?:exceeds?|is greater than)|'
    r'too many (?:input )?tokens|reduce the length of the (?:messages|input|prompt)', re.I)

@dataclass
class ModelResponse:
    content: str = ''
    reasoning: str = ''
    usage: dict = field(default_factory=dict)
    tool_calls: list | None = None
    assistant_message: dict = field(default_factory=dict)
    returned_model: str = ''
    finish_reason: str | None = None
    raw_response: dict = field(default_factory=dict)
    attempts: int = 1
    transport_attempts: list = field(default_factory=list)

class ChatCompletionProvider:
    def __init__(self, model, base_url, key_env='BENCHMARK_API_KEY', parameters=None, timeout=180, retries=2):
        if not base_url.startswith(('https://','http://')) or not model: raise ValueError('model and HTTP(S) URL required')
        self.model,self.base_url,self.key_env=model,base_url.rstrip('/'),key_env
        self.parameters=dict(parameters or {})
        if self.parameters.keys() & {'model','messages','tools','tool_choice','parallel_tool_calls','stream'}:
            raise ValueError('parameters cannot override the selected contract')
        self.timeout,self.retries=timeout,retries

    def payload(self,messages,tools=None):
        result=dict(self.parameters,model=self.model,messages=messages,stream=False)
        if tools is not None:
            # This API flag permits a list of calls in one response. The GUI
            # executor still executes that list sequentially in response order.
            result.update(tools=tools,tool_choice='auto',parallel_tool_calls=True)
        return result

    def complete(self,messages,tools=None):
        key=os.environ.get(self.key_env)
        if not key: raise ProviderError('missing credential environment variable: '+self.key_env)
        payload=self.payload(messages,tools)
        body=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode()
        transport_attempts=[]
        for attempt in range(self.retries+1):
            # ProxyHandler mutates Request.host/type/selector/_tunnel_host. A
            # reused HTTPS Request can become HTTP on a later retry. Rebuild it
            # each time; payload, authorization and retry policy stay identical.
            request=urllib.request.Request(self.base_url+'/chat/completions',data=body,
                headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
            started=time.monotonic();http_status=None;data=None
            try:
                with urllib.request.urlopen(request,timeout=self.timeout) as response:
                    http_status=response.status
                    data=response.read(16_000_001)
                    if len(data)>16_000_000: raise ProviderError('oversized provider response')
                    result=json.loads(data)
                transport_attempts.append({'attempt':attempt+1,'status':'received','http_status':http_status,
                                           'elapsed_seconds':time.monotonic()-started})
                break
            except urllib.error.HTTPError as exc:
                # Keep the request body intact for the retry below.
                try: error_body=exc.read(4000).decode('utf-8','replace')
                except Exception: error_body=''
                transport_attempts.append({'attempt':attempt+1,'status':'http_error','http_status':exc.code,
                                           'error_body':error_body,'elapsed_seconds':time.monotonic()-started})
                # 408 is a gateway request timeout; resending a model request has no GUI side effect.
                if exc.code not in (408,429,500,502,503,504) or attempt==self.retries:
                    overflow=exc.code in (400,413,422) and bool(CONTEXT_OVERFLOW.search(error_body))
                    raise ProviderError(f'provider HTTP status {exc.code}',transport_attempts,context_overflow=overflow) from None
            except (OSError, ValueError, http.client.HTTPException) as exc:
                transport_attempts.append({'attempt':attempt+1,'status':'transport_or_json_error','http_status':http_status,
                                           'error_type':type(exc).__name__,'elapsed_seconds':time.monotonic()-started})
                if attempt==self.retries: raise ProviderError('provider transport failure',transport_attempts) from None
            except ProviderError as exc:
                transport_attempts.append({'attempt':attempt+1,'status':'response_error','http_status':http_status,
                                           'error_type':type(exc).__name__,'elapsed_seconds':time.monotonic()-started})
                raise ProviderError(str(exc),transport_attempts) from None
            except RecursionError:
                transport_attempts.append({'attempt':attempt+1,'status':'response_error','http_status':http_status,
                                           'error_type':'RecursionError','elapsed_seconds':time.monotonic()-started})
                raise ProviderError('provider JSON nesting exceeds parser capacity',transport_attempts,data) from None
            # Only wait before another attempt, never after the final failure.
            time.sleep(TRANSPORT_RETRY_DELAYS_SECONDS[min(attempt, 1)])
        try:
            choice=result['choices'][0];message=choice['message']
            if not isinstance(message, dict): raise ValueError()
            usage = result.get('usage')
            if usage is not None and not isinstance(usage, dict): raise ValueError()
            content=message.get('content')
            if content is not None and not isinstance(content,str): raise ValueError()
            reasoning=message.get('reasoning_content') or message.get('reasoning') or ''
            if not isinstance(reasoning,str): raise ValueError()
            for name in ('reasoning_content', 'reasoning'):
                if message.get(name) is not None and not isinstance(message[name], str): raise ValueError()
            # Return actual model messages, not a synthesized tool call. In text
            # contracts a native call becomes a protocol error, not HTTP failure.
            saved={k:v for k,v in message.items() if k in ('role','content','reasoning_content','reasoning','tool_calls')}
            saved['role']='assistant'
            parsed = ModelResponse(content or '',reasoning,usage or {},message.get('tool_calls'),
                saved,result.get('model',''),choice.get('finish_reason'),result,attempt+1,transport_attempts)
            # Check exactly the representation saved by the runner. Invalid
            # service metadata must not escape into a generic runtime failure.
            # Keep received bytes on failure; never rewrite a model action.
            try:
                json.dumps(asdict(parsed), ensure_ascii=False, allow_nan=False).encode('utf-8')
            except (ValueError, TypeError, RecursionError, UnicodeError):
                raise ProviderError('provider response cannot be safely recorded',transport_attempts,data) from None
            return parsed
        except (KeyError,IndexError,TypeError,ValueError):
            raise ProviderError('unsupported provider response envelope',transport_attempts,data) from None
