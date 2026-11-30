"""Report and resume identity guards; all workers and task loading are fake."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness2.cli import environment_source_hash, sha
from harness2.config import HarnessConfig
from harness2.report import aggregate

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_SOURCE = 'synthetic-source-identity'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def task_identity(task_id):
    task = {'id': task_id, 'instruction': 'Synthetic task only.'}
    canonical = hashlib.sha256(json.dumps(task, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return task, canonical, 'raw-task-file-' + task_id


def provenance():
    return {'model': 'fixture', 'repeat': 0, 'source_manifest_sha256': SYNTHETIC_SOURCE,
        'suite_sha256': 'synthetic-suite', 'provider_parameters': {},
        'provider_endpoint_sha256': 'synthetic-endpoint',
        'environment_config_sha256': 'synthetic-environment-config',
        'osworld_source_sha256': 'synthetic-environment-source', 'reasoning_replay': 'provider_fields',
        'provider_request': {'timeout_seconds': 1200, 'transport_retries': 2},
        'completion_judge': {'model': 'synthetic-judge'}}


def episode(folder, config, task_id='a', score=1, prov=None):
    _, canonical, raw = task_identity(task_id)
    manifest = {'task_id': task_id, 'harness_id': config.id,
        'config': config.to_dict(), 'task_sha256': canonical,
        'provenance': {**(prov if prov is not None else provenance()), 'source_task_sha256': raw}}
    result = {'task_id': task_id, 'harness_id': config.id, 'status': 'scored',
        'score': score, 'score_source': 'osworld_grader', 'protocol_errors': 0, 'events': []}
    write(folder / 'manifest.json', manifest)
    write(folder / 'result.json', result)
    return manifest, result


class ReportRecordIdentity(unittest.TestCase):
    def test_formal_report_accepts_complete_matching_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = HarnessConfig()
            target = HarnessConfig(tool_set='primitive')
            episode(root / 'reference', reference, score=0)
            episode(root / 'target', target, score=1)
            report = aggregate(root, reference.id)
            self.assertEqual(len(report['summaries']), 2)
            self.assertEqual(report['paired_comparisons'][0]['common_episodes'], 1)
            self.assertEqual(report['paired_comparisons'][0]['mean_change'], 1)

    def test_synthetic_mode_is_explicit_and_does_not_hide_missing_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = HarnessConfig()
            manifest, _ = episode(root / 'a', config)
            manifest['provenance'] = {'model': 'fixture', 'source_manifest_sha256': 'fixture-source'}
            write(root / 'a/manifest.json', manifest)
            with self.assertRaises(ValueError):
                aggregate(root, config.id)
            report = aggregate(root, config.id, allow_synthetic=True)
            self.assertEqual(report['summaries'][0]['observed_score_mean'], 1)
            manifest.pop('config')
            write(root / 'a/manifest.json', manifest)
            with self.assertRaisesRegex(ValueError, 'complete recorded config'):
                aggregate(root, config.id, allow_synthetic=True)

    def test_conflicting_task_hashes_are_rejected_within_and_across_harnesses(self):
        for other_tool in ('unified_schema', 'primitive'):
            with self.subTest(other_tool=other_tool), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                reference = HarnessConfig()
                other = HarnessConfig(tool_set=other_tool)
                episode(root / 'a', reference, score=1)
                manifest, _ = episode(root / 'b', other, score=0)
                manifest['task_sha256'] = 'conflicting-task-definition'
                write(root / 'b/manifest.json', manifest)
                with self.assertRaisesRegex(ValueError, 'conflicting task definitions'):
                    aggregate(root, reference.id)

    def test_duplicate_logical_task_is_rejected_even_with_matching_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = HarnessConfig()
            episode(root / 'a', config)
            episode(root / 'b', config)
            with self.assertRaisesRegex(ValueError, 'duplicate model/harness/task/repeat'):
                aggregate(root, config.id)

    def test_orphan_result_cannot_disappear_from_report_denominator(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = HarnessConfig()
            episode(root / 'a', config, score=1)
            write(root / 'b/result.json', {'task_id': 'b', 'harness_id': config.id,
                'status': 'scored', 'score': 0, 'protocol_errors': 0})
            with self.assertRaisesRegex(ValueError, 'result has no manifest'):
                aggregate(root, config.id)

    def test_missing_provenance_or_config_is_not_replaced_by_defaults(self):
        for field in ('provenance', 'config'):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = HarnessConfig()
                manifest, _ = episode(root / 'a', config)
                manifest.pop(field)
                write(root / 'a/manifest.json', manifest)
                with self.assertRaises(ValueError):
                    aggregate(root, config.id)

    def test_formal_report_requires_its_scope_fields(self):
        for field in ('model', 'repeat', 'source_manifest_sha256', 'suite_sha256',
                      'provider_endpoint_sha256', 'provider_parameters',
                      'environment_config_sha256', 'osworld_source_sha256', 'reasoning_replay', 'provider_request',
                      'completion_judge'):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = HarnessConfig()
                manifest, _ = episode(root / 'a', config)
                manifest['provenance'].pop(field)
                write(root / 'a/manifest.json', manifest)
                with self.assertRaises(ValueError):
                    aggregate(root, config.id)


class DispatchRecordIdentity(unittest.TestCase):
    def exercise(self, fault=None, *, new_result_fault=False):
        spec = importlib.util.spec_from_file_location('record_identity_dispatch', ROOT / 'tools/run_matrix.py')
        dispatch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dispatch)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            local_a, local_b = root / 'local_a', root / 'local_b'
            for folder, label in ((local_a, 'A'), (local_b, 'B')):
                (folder / 'desktop_env').mkdir(parents=True)
                (folder / 'desktop_env/__init__.py').write_text(f'VERSION = {label!r}\n')
            config = HarnessConfig()
            plan, env, output = root / 'plan.json', root / 'env.json', root / 'episodes'
            tasks = ['a', 'b', 'c'] if new_result_fault else ['a', 'b']
            write(plan, {'conditions': [{'id': config.id, **config.to_dict()}], 'task_ids': tasks,
                'repeats': 1, 'source_manifest_sha256': SYNTHETIC_SOURCE, 'suite_sha256': 'synthetic-suite'})
            write(env, {'backend': 'local'})
            judge = root / 'judge.json'
            write(judge, {'base_url': 'https://judge.invalid', 'model': 'synthetic-judge',
                          'token_file': str(root / 'never-read.token')})
            from harness2.judge import CompletionJudge
            prov = {**provenance(), 'plan_sha256': sha(plan), 'environment_config_sha256': sha(env),
                'completion_judge': CompletionJudge.from_config(judge).identity(),
                'provider_endpoint_sha256': hashlib.sha256(b'https://fixture.invalid').hexdigest(),
                'osworld_source_sha256': environment_source_hash(local_a)}
            old_folder = output / config.id / 'repeat_0/a'
            manifest, result = episode(old_folder, config, prov=prov)
            if fault == 'config':
                manifest['config']['max_decisions'] = 100
            elif fault == 'score':
                result['score'] = 'not-a-number'
            elif fault == 'task_hash':
                manifest['task_sha256'] = 'wrong-task-hash'
            elif fault in ('source_task_sha256', 'suite_sha256'):
                manifest['provenance'][fault] = 'wrong-identity'
            write(old_folder / 'manifest.json', manifest)
            write(old_folder / 'result.json', result)
            launched = []

            def read_execution(plan_path, harness_id, task_id):
                task, _, raw = task_identity(task_id)
                return {}, config, task, {'sha256': raw}

            def subprocess_stub(cmd, **kwargs):
                # This function does not execute cmd or import DesktopEnv.
                launched.append(cmd)
                task_id = cmd[cmd.index('--task-id') + 1]
                dest = Path(cmd[cmd.index('--output') + 1])
                new_manifest, _ = episode(dest, config, task_id, prov=copy.deepcopy(prov))
                if new_result_fault:
                    new_manifest['task_sha256'] = 'wrong-new-result-task-hash'
                    write(dest / 'manifest.json', new_manifest)
                return SimpleNamespace(returncode=0)

            selected_source = local_b if fault == 'local_source' else local_a
            argv = ['run_matrix.py', '--plan', str(plan), '--model', 'fixture',
                '--base-url', 'https://fixture.invalid', '--env-config', str(env),
                '--output', str(output), '--osworld-root', str(selected_source),
                '--key-env', 'SYNTHETIC_RECORD_TEST_KEY', '--concurrency', '1', '--execute',
                '--reasoning-replay', 'provider_fields', '--request-timeout', '1200',
                '--completion-judge-config', str(judge)]
            error = None
            with patch.object(sys, 'argv', argv), patch.dict(os.environ, {'SYNTHETIC_RECORD_TEST_KEY': 'synthetic'}), \
                 patch.object(dispatch, 'verify_sources', return_value=SYNTHETIC_SOURCE), \
                 patch.object(dispatch, 'read_execution', side_effect=read_execution), \
                 patch.object(dispatch.subprocess, 'run', side_effect=subprocess_stub), contextlib.redirect_stdout(io.StringIO()):
                try:
                    dispatch.main()
                except (ValueError, SystemExit) as caught:
                    error = caught
            progress = json.loads((output / 'progress.json').read_text()) if (output / 'progress.json').exists() else None
            return error, len(launched), progress

    def test_valid_resume_runs_only_missing_task(self):
        error, launched, progress = self.exercise()
        self.assertIsNone(error)
        self.assertEqual(launched, 1)
        self.assertEqual(progress['status'], 'completed')
        self.assertEqual((progress['existing_results'], progress['new_results']), (1, 1))

    def test_invalid_existing_identity_or_score_blocks_every_new_worker(self):
        for fault in ('local_source', 'config', 'score', 'task_hash', 'source_task_sha256', 'suite_sha256'):
            with self.subTest(fault=fault):
                error, launched, _ = self.exercise(fault)
                self.assertIsInstance(error, ValueError)
                self.assertEqual(launched, 0)

    def test_new_result_identity_failure_stops_remaining_dispatch(self):
        error, launched, progress = self.exercise(new_result_fault=True)
        self.assertIsInstance(error, SystemExit)
        self.assertEqual(error.code, 2)
        self.assertEqual(launched, 1)
        self.assertEqual(progress['status'], 'infrastructure_review_required')
        self.assertEqual(progress['remaining_unstarted'], 1)


if __name__ == '__main__':
    unittest.main()
