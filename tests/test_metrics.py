"""Paper metrics: score-file metrics, HI properties, and report integration."""
import json
from pathlib import Path
import tempfile
import unittest

from harness2.config import HarnessConfig
from harness2.metrics import harness_index, score_file_metrics, summarize
from harness2.report import aggregate


class ScoreFile(unittest.TestCase):
    def write(self, folder, models):
        path = Path(folder) / 'scores.json'
        path.write_text(json.dumps({'configs': [{'id': 'a'}, {'id': 'b'}], 'tasks': [{'id': 't1'}, {'id': 't2'}], 'models': models}))
        return path

    def test_rows_sorted_by_hi(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.write(temp, [{'id': 'low', 'label': 'Low', 'scores': [[0, 1], [0, 0]]},
                                     {'id': 'high', 'label': 'High', 'scores': [[1, 1], [1, 0]]}])
            rows = score_file_metrics(path)
        self.assertEqual([r['model'] for r in rows], ['High', 'Low'])
        self.assertEqual((rows[0]['mean'], rows[0]['worst'], rows[0]['best']), (75, 50, 100))
        self.assertEqual((rows[0]['harnesses'], rows[0]['tasks']), (2, 2))

    def test_rejects_invalid_scores_with_model_and_cell(self):
        with tempfile.TemporaryDirectory() as temp:
            for score in (True, False, None, '0.5', -0.01, 1.01, float('nan'), float('inf'), -float('inf')):
                with self.subTest(score=score):
                    path = self.write(temp, [{'id': 'bad-model', 'label': 'M', 'scores': [[0, 1], [score, .5]]}])
                    with self.assertRaisesRegex(ValueError, r'bad-model.*scores\[1\]\[0\]'):
                        score_file_metrics(path)

    def test_accepts_fractional_scores_and_endpoints(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.write(temp, [{'id': 'm', 'label': 'M', 'scores': [[0, 1], [.25, .75]]}])
            [row] = score_file_metrics(path)
        self.assertEqual(row['mean'], 50)
        self.assertEqual(row['hi'], round(harness_index([[0, 1], [.25, .75]]), 2))

    def test_rejects_matrix_that_does_not_match_configs(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.write(temp, [{'id': 'm', 'label': 'M', 'scores': [[1, 1]]}])
            with self.assertRaises(ValueError):
                score_file_metrics(path)


class HarnessIndexProperties(unittest.TestCase):
    def test_constant_score_gives_that_score(self):
        self.assertAlmostEqual(harness_index([[.4, .4], [.4, .4]]), 40)

    def test_dispersion_lowers_hi_at_fixed_mean(self):
        # Half 0 / half 100: mean 50, HI = 100 - sqrt(5000) = 29.29.
        self.assertAlmostEqual(harness_index([[0], [1]]), 100 - 5000 ** .5)

    def test_summary_statistics(self):
        stats = summarize([[0, 1], [1, 1]])
        self.assertAlmostEqual(stats['mean'], 75)
        self.assertEqual((stats['worst'], stats['best']), (50, 100))

    def test_rejects_ragged_matrix(self):
        with self.assertRaises(ValueError):
            summarize([[1, 0], [1]])


class ReportMetrics(unittest.TestCase):
    def write_episode(self, root, name, config, task, score):
        harness = config.id
        folder = root / name;folder.mkdir()
        manifest = {'task_id': task, 'harness_id': harness, 'task_sha256': task + '-sha',
                    'config': config.to_dict(), 'provenance': {'model': 'fixture', 'source_manifest_sha256': 'one'}}
        result = {'task_id': task, 'harness_id': harness, 'status': 'scored', 'score': score, 'protocol_errors': 0}
        (folder / 'manifest.json').write_text(json.dumps(manifest));(folder / 'result.json').write_text(json.dumps(result))

    def test_complete_matrix_gets_model_metrics(self):
        configs = [HarnessConfig(), HarnessConfig(tool_set='primitive')]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_episode(root, 'a', configs[0], 't1', 1);self.write_episode(root, 'b', configs[0], 't2', 1)
            self.write_episode(root, 'c', configs[1], 't1', 0)
            [model] = aggregate(root, configs[0].id, allow_synthetic=True)['models']
            self.assertEqual((model['complete'], model['missing_cells']), (False, 1))
            self.write_episode(root, 'd', configs[1], 't2', 1)
            [model] = aggregate(root, configs[0].id, allow_synthetic=True)['models']
            self.assertTrue(model['complete'])
            self.assertEqual((model['mean'], model['worst'], model['best']), (75, 50, 100))
            self.assertAlmostEqual(model['hi'], (29.289321881345245 + 100) / 2)


if __name__ == '__main__': unittest.main()
