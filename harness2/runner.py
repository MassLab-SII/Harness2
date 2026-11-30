"""Shared loop: unchanged-request format retries, then ordered validated actions."""
import copy
import hashlib
import json
import math
import time
from pathlib import Path
from dataclasses import asdict
from .history import Turn, describe_decision, build_messages, present_image, REASONING_REPLAY
from .prompt import render_prompt
from .protocol import ProtocolError, decode_response
from .completion import POLICY as COMPLETION_POLICY
from .judge import CompletionJudgeError, eligible as judge_eligible
from .provider import ProviderError
from .backend import EnvironmentError
from .tools import ToolGroup

FORMAT_ATTEMPTS = 3


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def write_diagnostic_json(path, data):
    """Save returned diagnostics without replacing a task's outcome on bad data.

    Normal receipts retain their exact JSON representation. The fallback is
    explicitly a Python representation, never a valid grade or raw HTTP body.
    Disk/permission errors are not hidden by this serialization-only fallback.
    """
    path = Path(path)
    try:
        write_json(path, data)
    except (ValueError, TypeError, RecursionError, UnicodeError) as exc:
        try: representation = repr(data)
        except Exception as repr_error:
            representation = '<representation failed: ' + type(repr_error).__name__ + '>'
        fallback = path.with_suffix('.unserializable.txt')
        fallback.write_bytes(representation.encode('utf-8', errors='backslashreplace'))
        write_json(path, {'diagnostic_serialization_error': type(exc).__name__,
                         'representation_format': 'python_repr_not_raw_http',
                         'representation_file': fallback.name})


def run_episode(config, task, provider, backend, output, provenance=None, reasoning_replay='provider_fields',
                completion_judge=None):
    if reasoning_replay not in REASONING_REPLAY: raise ValueError('unknown reasoning replay policy')
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    group = ToolGroup(config.tool_set, config.size); prompt = render_prompt(config.output_contract, group)
    native_tools = group.native_tools() if config.output_contract == 'native_tool_calls' else None
    if hasattr(backend, 'session_record'): backend.session_record = output/'environment_session.json'
    write_json(output/'manifest.json', {'harness_id': config.id, 'config': config.to_dict(), 'task_id': task['id'],
        'task_sha256': hashlib.sha256(json.dumps(task, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        'system_prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(), 'provenance': provenance or {},
        'format_policy': {'max_attempts_per_decision': FORMAT_ATTEMPTS, 'feedback': False,
                          'unchanged_request': True, 'exhausted_score': 0},
        'action_policy': {'order': 'sequential', 'validate_all_before_execution': True},
        'completion_policy': COMPLETION_POLICY,
        # None: deterministic rules only (v0.2.23 behaviour). Formal runs pass a judge.
        'completion_judge': completion_judge.identity() if completion_judge is not None else None,
        'history_policy': {'layout': 'chronological_screenshots', 'reasoning_replay': reasoning_replay,
                           'previous_operations': 'action_line_else_first_sentence_else_calls_without_positions'},
        'environment_runtime_controls': getattr(backend, 'runtime_controls', {})})
    (output/'system_prompt.txt').write_text(prompt)
    turns = []; events = []; terminal = ''; score = None; started = time.time()
    usage = {}; primitive_count = 0; static_count = 0; timings = {}; model_requests = 0; tool_call_count = 0
    result = {'task_id': task['id'], 'harness_id': config.id, 'status': 'running', 'score': None, 'score_source': None}
    write_json(output/'progress.json', {'status': 'setting_up', 'updated_at': time.time()})
    try:
        setup_start = time.monotonic()
        try: image = backend.reset(task)
        finally: timings['setup_seconds'] = time.monotonic()-setup_start
        for decision in range(1, config.max_decisions+1):
            folder = output/f'decision_{decision:03d}'; folder.mkdir()
            (folder/'observation.png').write_bytes(image)
            (folder/'model_image.png').write_bytes(present_image(image, config.size))
            messages, input_text = build_messages(config, prompt, task['instruction'], turns, image, reasoning_replay)
            payload = provider.payload(copy.deepcopy(messages), copy.deepcopy(native_tools))
            write_json(folder/'request.json', payload)
            request_sha = hashlib.sha256((folder/'request.json').read_bytes()).hexdigest()
            request_seconds = 0
            for attempt in range(1, FORMAT_ATTEMPTS+1):
                attempt_dir = folder/f'format_attempt_{attempt:02d}'; attempt_dir.mkdir()
                write_json(attempt_dir/'request_reference.json', {'request': '../request.json', 'sha256': request_sha})
                write_json(output/'progress.json', {'status': 'requesting_model', 'decision': decision,
                           'format_attempt': attempt, 'updated_at': time.time()})
                # Long model waits must not let the owned desktop lease lapse.
                if hasattr(backend, 'heartbeat'): backend.heartbeat()
                request_start = time.monotonic(); model_requests += 1
                try:
                    response = provider.complete(copy.deepcopy(messages), copy.deepcopy(native_tools))
                except ProviderError as exc:
                    write_json(attempt_dir/'provider_error.json', {'error': str(exc), 'transport_attempts': exc.transport_attempts,
                                                                   'context_overflow': exc.context_overflow})
                    if isinstance(exc.raw_response_bytes, bytes):
                        (attempt_dir/'provider_response.raw').write_bytes(exc.raw_response_bytes)
                    # At decision 1 there is no history to outgrow: that is a
                    # request/configuration problem and stays unscored.
                    if not exc.context_overflow or decision == 1: raise
                    # The context no longer fits: like budget exhaustion, grade the
                    # environment as it stands. Nothing from this decision executes.
                    terminal = 'context_exhausted'
                    events.append({'decision': decision, 'kind': terminal, 'format_attempt': attempt})
                    write_json(folder/'receipt.json', {'status': terminal, 'action_executed': False})
                    break
                finally:
                    elapsed = time.monotonic()-request_start; request_seconds += elapsed
                    write_json(attempt_dir/'timing.json', {'model_request_seconds': elapsed})
                    write_json(folder/'timing.json', {'model_request_seconds': request_seconds, 'model_requests': attempt})
                write_json(attempt_dir/'response.json', asdict(response))
                # Convenience copy; every attempt remains in its own immutable folder.
                write_json(folder/'response.json', asdict(response))
                for key, value in (response.usage or {}).items():
                    if type(value) in (int, float): usage[key] = usage.get(key, 0)+value
                try:
                    parsed = decode_response(response.content, config.output_contract, group.tools, response.tool_calls)
                    if parsed.completion:
                        terminal = 'completion_declaration'
                        receipt = {'status': terminal, 'action_executed': False, **parsed.completion}
                        write_json(attempt_dir/'validation.json', receipt)
                        write_json(folder/'completion.json', parsed.completion)
                        write_json(folder/'receipt.json', receipt)
                        write_json(folder/'calls.json', [])
                        write_json(folder/'execution_plans.json', [])
                        events.append({'decision': decision, 'kind': terminal, **parsed.completion})
                        break
                    calls = parsed.calls
                    plans = group.compile_calls(calls, *config.size)
                except ProtocolError as exc:
                    # Pure prose that the fixed forms missed: ask only whether it
                    # declares the whole task finished. A failed judge raises and
                    # leaves the episode unscored; it never becomes a 0 or a 1.
                    if completion_judge is not None and judge_eligible(response.content, response.tool_calls, group.tools):
                        verdict = completion_judge.judge(task['instruction'], response.content, attempt_dir/'completion_judge')
                        if verdict == 'completion':
                            terminal = 'completion_declaration'
                            completion = {'rule': 'completion_judge', 'statement': response.content,
                                          'judge_record': attempt_dir.name+'/completion_judge/verdict.json',
                                          'parser_error': str(exc)}
                            receipt = {'status': terminal, 'action_executed': False, **completion}
                            write_json(attempt_dir/'validation.json', receipt)
                            write_json(folder/'completion.json', completion)
                            write_json(folder/'receipt.json', receipt)
                            write_json(folder/'calls.json', [])
                            write_json(folder/'execution_plans.json', [])
                            events.append({'decision': decision, 'kind': terminal, 'rule': 'completion_judge',
                                           'format_attempt': attempt})
                            break
                    receipt = {'status': 'protocol_error', 'error': str(exc), 'format_attempt': attempt, 'action_executed': False}
                    events.append({'decision': decision, 'kind': 'protocol_error', **receipt})
                    write_json(attempt_dir/'validation.json', receipt)
                    write_json(folder/'receipt.json', receipt)
                    if attempt == FORMAT_ATTEMPTS:
                        score = 0.0; terminal = 'format_retry_exhausted'
                        result.update(status='scored', score_source='format_retry_exhausted')
                        events.append({'decision': decision, 'kind': 'format_retry_exhausted', 'attempts': attempt})
                else:
                    write_json(attempt_dir/'validation.json', {'status': 'valid', 'call_count': len(calls)})
                    break
            if result['status'] != 'running' or terminal in ('completion_declaration', 'context_exhausted'): break
            write_json(folder/'calls.json', [call.to_dict() for call in calls])
            write_json(folder/'execution_plans.json', [asdict(plan) for plan in plans])
            if len(calls) == 1:
                write_json(folder/'call.json', calls[0].to_dict())
                write_json(folder/'execution_plan.json', asdict(plans[0]))
            receipts = []; categories = []
            for action_index, (call, plan) in enumerate(zip(calls, plans), 1):
                action_dir = folder/f'action_{action_index:03d}'; action_dir.mkdir()
                write_json(action_dir/'call.json', call.to_dict()); write_json(action_dir/'execution_plan.json', asdict(plan))
                write_json(output/'progress.json', {'status': 'executing', 'decision': decision,
                           'action_index': action_index, 'updated_at': time.time()})
                tool_call_count += 1; static_count += plan.static_gui_call_count
                try:
                    next_image, receipt = backend.execute(plan)
                except Exception as exc:
                    primitive_count = None
                    receipt = {'status': 'environment_error', 'error_type': type(exc).__name__,
                               'phase': getattr(exc, 'phase', 'execute'), 'side_effects': 'unknown',
                               'execution_detail': getattr(exc, 'receipt', None)}
                    write_json(action_dir/'receipt.json', receipt); receipts.append(receipt)
                    events.append({'decision': decision, 'action_index': action_index, 'kind': 'environment_error', **receipt})
                    result['status'] = 'environment_error'; break
                write_json(action_dir/'receipt.json', receipt); receipts.append(receipt)
                (action_dir/'after.png').write_bytes(next_image)
                categories.extend(plan.action_categories)
                primitive_count = None if primitive_count is None or plan.primitive_count is None else primitive_count+plan.primitive_count
                terminal = plan.terminal
            receipt = {'status': 'sequence_returned' if result['status'] == 'running' else 'environment_error',
                       'planned_calls': len(calls), 'attempted_calls': len(receipts), 'actions': receipts}
            write_json(folder/'receipt.json', receipt)
            if result['status'] != 'running': break
            described = describe_decision(response.content, config.output_contract)
            description = described['description']
            write_json(folder/'operation.json', {'description': description, 'description_source': described['source'],
                                                 'action_categories': categories})
            turns.append(Turn(decision, input_text, image, response.content, response.reasoning,
                calls[0] if len(calls) == 1 else None, receipt, response.assistant_message, tuple(categories), calls,
                description))
            image = next_image
            (folder/'after.png').write_bytes(image)
            if terminal: break
        else: terminal = 'budget_exhausted'
        if result['status'] == 'running':
            write_json(output/'progress.json', {'status': 'grading', 'updated_at': time.time()})
            grade_start = time.monotonic()
            try:
                score = backend.evaluate()
                if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError('grader returned invalid score')
                result.update(status='scored', score_source='osworld_grader')
            except Exception as exc:
                score = None; result['status'] = 'grader_error'
                events.append({'kind': 'grader_error', 'error_type': type(exc).__name__})
            finally:
                timings['grading_seconds'] = time.monotonic()-grade_start
                write_diagnostic_json(output/'grader_response.json', getattr(backend, 'last_evaluation', None))
    except KeyboardInterrupt:
        result['status'] = 'interrupted'; events.append({'kind': 'interrupted', 'source': 'local_interrupt'})
    except ProviderError as exc:
        result['status'] = 'provider_error'
        detail = {'kind': 'provider_error', 'error': str(exc), 'transport_attempts': exc.transport_attempts}
        events.append(detail); write_json(output/'provider_error.json', detail)
    except CompletionJudgeError as exc:
        result['status'] = 'completion_judge_error'
        events.append({'kind': 'completion_judge_error', 'error': str(exc)})
    except EnvironmentError as exc:
        result['status'] = 'environment_error'
        events.append({'kind': 'environment_error', 'phase': getattr(exc, 'phase', 'setup'),
                       'error': str(exc), 'execution_detail': getattr(exc, 'receipt', None)})
    except Exception as exc:
        result['status'] = 'setup_or_runtime_error'
        events.append({'kind': 'setup_or_runtime_error', 'error_type': type(exc).__name__, 'error': str(exc)[:500]})
    finally:
        close_start = time.monotonic()
        try: backend.close()
        except Exception as exc:
            detail = {'kind': 'cleanup_error', 'error_type': type(exc).__name__,
                      'phase': getattr(exc, 'phase', 'close'), 'error': str(exc),
                      'execution_detail': getattr(exc, 'receipt', None),
                      'service_id': getattr(backend, 'service_id', None)}
            write_diagnostic_json(output/'cleanup_error.json', detail)
            # Keep result.json finite even if returned cleanup metadata is not.
            events.append({'kind': 'cleanup_error', 'error_type': type(exc).__name__,
                           'phase': detail['phase'], 'diagnostic_file': 'cleanup_error.json'})
        timings['cleanup_seconds'] = time.monotonic()-close_start
        result.update(score=score, terminal=terminal, decisions=len(list(output.glob('decision_*'))), events=events,
            protocol_errors=sum(e['kind'] == 'protocol_error' for e in events), primitive_count=primitive_count,
            static_gui_call_count=static_count, tool_call_count=tool_call_count, model_requests=model_requests,
            usage=usage, timings=timings, elapsed_seconds=time.time()-started)
        write_json(output/'result.json', result)
        write_json(output/'progress.json', {'status': result['status'], 'updated_at': time.time()})
    return result
