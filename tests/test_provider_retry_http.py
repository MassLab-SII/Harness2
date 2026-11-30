"""Retryable HTTP errors go through the real urllib stack, then succeed."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import threading
import unittest
from unittest.mock import patch
from harness2.provider import ChatCompletionProvider, ProviderError

OK = {'choices': [{'message': {'role': 'assistant', 'content': 'hi'}, 'finish_reason': 'stop'}], 'usage': {}}


def serve(statuses):
    bodies = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies.append(self.rfile.read(int(self.headers['Content-Length'])))
            status, text = statuses.pop(0)
            data = json.dumps(OK).encode() if status == 200 else text.encode()
            self.send_response(status); self.send_header('Content-Length', str(len(data))); self.end_headers()
            self.wfile.write(data)
        def log_message(self, *args): pass
    server = HTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, bodies


class RetryOverRealHttp(unittest.TestCase):
    def setUp(self):
        os.environ['RETRY_TEST_KEY'] = 'synthetic'
        self.env = patch.dict(os.environ, {'NO_PROXY': '127.0.0.1', 'no_proxy': '127.0.0.1'}); self.env.start()
    def tearDown(self): self.env.stop()

    def test_retry_resends_identical_request_body(self):
        for status in (408, 429, 500, 502, 503, 504):
            with self.subTest(status=status):
                server, bodies = serve([(status, 'temporarily overloaded'), (200, '')])
                provider = ChatCompletionProvider('m', f'http://127.0.0.1:{server.server_port}', 'RETRY_TEST_KEY', timeout=30)
                with patch('harness2.provider.time.sleep'):
                    response = provider.complete([{'role': 'user', 'content': 'x'}])
                server.shutdown()
                self.assertEqual(response.content, 'hi')
                self.assertEqual(len(bodies), 2)
                self.assertEqual(bodies[0], bodies[1])
                self.assertEqual(response.transport_attempts[0]['error_body'], 'temporarily overloaded')

    def test_overflow_body_is_read_without_touching_the_request(self):
        server, bodies = serve([(400, "This model's maximum context length is 131072 tokens")])
        provider = ChatCompletionProvider('m', f'http://127.0.0.1:{server.server_port}', 'RETRY_TEST_KEY', timeout=30)
        with self.assertRaises(ProviderError) as caught:
            provider.complete([{'role': 'user', 'content': 'x'}])
        server.shutdown()
        self.assertTrue(caught.exception.context_overflow)
        self.assertEqual(len(bodies), 1)


if __name__ == '__main__':
    unittest.main()
