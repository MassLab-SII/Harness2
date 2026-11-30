"""Synthetic transport checks: exact 2/6 waits, unchanged requests and failures."""
import io
import json
import os
import urllib.error
import unittest
from unittest.mock import call, patch
from harness2.provider import ChatCompletionProvider, ProviderError, TRANSPORT_RETRY_DELAYS_SECONDS
from harness2.judge import CompletionJudge


OK = {'choices':[{'message':{'role':'assistant','content':'OK'},'finish_reason':'stop'}], 'usage':{}}


class Reply:
    status = 200
    def __init__(self, body=OK): self.body = json.dumps(body).encode()
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self, limit): return self.body


def http_error(status):
    return urllib.error.HTTPError('https://synthetic.invalid/v1/chat/completions',status,
        'synthetic failure',{},io.BytesIO(b'temporarily unavailable'))


class TransportRetryWaits(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {'RETRY_WAIT_TEST_KEY':'synthetic-only'})
        self.env.start()
        self.client = ChatCompletionProvider('fixture','https://synthetic.invalid/v1',
            'RETRY_WAIT_TEST_KEY',{'max_tokens':16384,'reasoning_effort':'xhigh'},timeout=600)
        self.messages = [{'role':'user','content':'synthetic fixture'}]

    def tearDown(self): self.env.stop()

    def test_timeout_then_timeout_then_success_waits_two_and_six(self):
        with patch('harness2.provider.urllib.request.urlopen',side_effect=[TimeoutError(),TimeoutError(),Reply()]) as opened, patch('harness2.provider.time.sleep') as slept:
            reply = self.client.complete(self.messages)
        self.assertEqual(slept.call_args_list,[call(2),call(6)])
        self.assertEqual(reply.attempts,3)
        self.assertEqual(reply.content,'OK')
        requests = [c.args[0] for c in opened.call_args_list]
        self.assertEqual(len({id(r) for r in requests}),3)
        self.assertTrue(all(r.data==requests[0].data for r in requests))
        self.assertTrue(all(c.kwargs['timeout']==600 for c in opened.call_args_list))
        self.assertEqual([r.get_header('Authorization') for r in requests],['Bearer synthetic-only']*3)

    def test_final_timeout_keeps_three_attempts_without_final_sleep(self):
        with patch('harness2.provider.urllib.request.urlopen',side_effect=TimeoutError()) as opened, patch('harness2.provider.time.sleep') as slept:
            with self.assertRaises(ProviderError) as caught:
                self.client.complete(self.messages)
        self.assertEqual(opened.call_count,3)
        self.assertEqual(slept.call_args_list,[call(2),call(6)])
        self.assertEqual([a['error_type'] for a in caught.exception.transport_attempts],['TimeoutError']*3)
        self.assertTrue(all(a['http_status'] is None for a in caught.exception.transport_attempts))

    def test_retryable_http_codes_use_same_two_and_six_waits(self):
        for status in (408,429,500,502,503,504):
            with self.subTest(status=status), patch('harness2.provider.urllib.request.urlopen',side_effect=[http_error(status),http_error(status),Reply()]) as opened, patch('harness2.provider.time.sleep') as slept:
                reply = self.client.complete(self.messages)
            self.assertEqual(slept.call_args_list,[call(2),call(6)])
            self.assertEqual([a['http_status'] for a in reply.transport_attempts],[status,status,200])
            self.assertEqual(len({c.args[0].data for c in opened.call_args_list}),1)

    def test_final_rate_limit_keeps_error_and_does_not_sleep_again(self):
        with patch('harness2.provider.urllib.request.urlopen',side_effect=[http_error(429),http_error(429),http_error(429)]) as opened, patch('harness2.provider.time.sleep') as slept:
            with self.assertRaises(ProviderError) as caught:
                self.client.complete(self.messages)
        self.assertEqual(opened.call_count,3)
        self.assertEqual(slept.call_args_list,[call(2),call(6)])
        self.assertEqual([a['http_status'] for a in caught.exception.transport_attempts],[429]*3)

    def test_nonretryable_http_still_fails_immediately(self):
        for status in (400,401,403,404,413,422):
            with self.subTest(status=status), patch('harness2.provider.urllib.request.urlopen',side_effect=http_error(status)) as opened, patch('harness2.provider.time.sleep') as slept:
                with self.assertRaises(ProviderError): self.client.complete(self.messages)
            self.assertEqual(opened.call_count,1)
            slept.assert_not_called()

    def test_success_and_invalid_envelope_have_no_wait(self):
        for body in (OK,{'choices':[]}):
            with self.subTest(body=body), patch('harness2.provider.urllib.request.urlopen',return_value=Reply(body)) as opened, patch('harness2.provider.time.sleep') as slept:
                if body==OK: self.client.complete(self.messages)
                else:
                    with self.assertRaises(ProviderError): self.client.complete(self.messages)
            self.assertEqual(opened.call_count,1)
            slept.assert_not_called()

    def test_configured_zero_and_one_retry_are_not_expanded(self):
        for retries in (0,1):
            client = ChatCompletionProvider('fixture','https://synthetic.invalid/v1','RETRY_WAIT_TEST_KEY',retries=retries)
            with self.subTest(retries=retries), patch('harness2.provider.urllib.request.urlopen',side_effect=TimeoutError()) as opened, patch('harness2.provider.time.sleep') as slept:
                with self.assertRaises(ProviderError): client.complete(self.messages)
            self.assertEqual(opened.call_count,retries+1)
            self.assertEqual(slept.call_args_list,[call(2)] if retries else [])

    def test_runtime_waits_are_not_model_parameters(self):
        self.assertEqual(TRANSPORT_RETRY_DELAYS_SECONDS,(2,6))
        self.assertEqual(self.client.retries,2)
        self.assertEqual(set(self.client.payload(self.messages)),
            {'model','messages','stream','max_tokens','reasoning_effort'})

    def test_judge_timeout_waits_use_same_schedule(self):
        judge = CompletionJudge('https://synthetic.invalid','fixture','unused-synthetic-path',timeout=120,retries=2)
        with patch('harness2.judge.read_token',return_value='synthetic-only'), patch('harness2.judge.urllib.request.urlopen',side_effect=[TimeoutError(),TimeoutError(),Reply()]) as opened, patch('harness2.judge.time.sleep') as slept:
            body, attempts = judge._post(b'synthetic body')
        self.assertEqual(slept.call_args_list,[call(2),call(6)])
        self.assertEqual(len(attempts),3)
        self.assertEqual(body,OK)
        self.assertTrue(all(c.args[0].data==b'synthetic body' for c in opened.call_args_list))

    def test_judge_final_failure_does_not_add_a_sleep(self):
        judge = CompletionJudge('https://synthetic.invalid','fixture','unused-synthetic-path',retries=2)
        with patch('harness2.judge.read_token',return_value='synthetic-only'), patch('harness2.judge.urllib.request.urlopen',side_effect=[http_error(429),http_error(429),http_error(429)]), patch('harness2.judge.time.sleep') as slept:
            body, attempts = judge._post(b'synthetic body')
        self.assertIsNone(body)
        self.assertEqual(len(attempts),3)
        self.assertEqual(slept.call_args_list,[call(2),call(6)])

    def test_judge_nonretryable_error_still_has_no_wait(self):
        judge = CompletionJudge('https://synthetic.invalid','fixture','unused-synthetic-path',retries=2)
        with patch('harness2.judge.read_token',return_value='synthetic-only'), patch('harness2.judge.urllib.request.urlopen',side_effect=http_error(401)) as opened, patch('harness2.judge.time.sleep') as slept:
            body, attempts = judge._post(b'synthetic body')
        self.assertIsNone(body)
        self.assertEqual(opened.call_count,1)
        slept.assert_not_called()


if __name__ == '__main__':
    unittest.main()
