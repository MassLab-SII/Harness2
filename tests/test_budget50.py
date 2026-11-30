"""Exercise the actual default-budget loop with fake provider and desktop."""
from pathlib import Path
import tempfile
import unittest

from harness2.config import HarnessConfig
from harness2.protocol import ToolCall
from harness2.provider import ModelResponse
from test_retry_sequences import Backend, Provider, response, run


class DefaultBudget(unittest.TestCase):
    def test_fiftieth_decision_retries_and_sequence_finish_before_grading(self):
        config = HarnessConfig('text_json', tool_set='primitive', image_count=1,
            history_policy='recent_k', pause_seconds=0)
        self.assertEqual(config.max_decisions, 50)
        click = ToolCall('click', {'x': 10, 'y': 20})
        single = response([click], 'text_json')
        double = response([click, click], 'text_json')
        provider = Provider([single] * 49 + [ModelResponse('invalid')] * 2 + [double])
        backend = Backend()
        original_grade = backend.evaluate

        def grade_after_last_action():
            self.assertEqual(len(backend.calls), 51)
            return original_grade()

        backend.evaluate = grade_after_last_action
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'episode'
            result = run(config, provider, backend, output)
            self.assertTrue((output / 'decision_050/action_002/after.png').is_file())
            self.assertFalse((output / 'decision_051').exists())
        self.assertEqual((result['status'], result['terminal'], result['score_source'], result['score']),
            ('scored', 'budget_exhausted', 'osworld_grader', .75))
        self.assertEqual((result['decisions'], result['model_requests'], result['tool_call_count']), (50, 52, 51))
        self.assertEqual(result['protocol_errors'], 2)
        self.assertEqual(provider.inputs[49], provider.inputs[50])
        self.assertEqual(provider.inputs[50], provider.inputs[51])
        self.assertEqual(backend.grades, 1)
        self.assertTrue(backend.closed)


if __name__ == '__main__':
    unittest.main()
