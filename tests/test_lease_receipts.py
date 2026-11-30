"""Lease confirmation and local execution receipts using only fake services."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from harness2.backend import EnvironmentError, OSWorldBackend, RemoteOSWorldBackend
from harness2.protocol import ToolCall
from harness2.tools import ToolGroup
from test_benchmark import png


UNCONFIRMED = ({}, {'error': 'synthetic operation failed'}, {'code': 1})


class LeaseConfirmation(unittest.TestCase):
    def remote(self):
        backend = RemoteOSWorldBackend('http://fixture.invalid', pause_seconds=0,
            setup_wait_seconds=0, grade_wait_seconds=0)
        # Every operation below replaces _json/observe. Any missed route must
        # fail locally rather than attempting a network request.
        backend.client.post = Mock(side_effect=AssertionError('network forbidden'))
        self.addCleanup(backend.client.close)
        return backend

    def test_release_requires_confirmation_before_dropping_ownership(self):
        for reply in UNCONFIRMED:
            with self.subTest(reply=reply):
                backend = self.remote()
                backend.service_id = 'synthetic_owned'
                backend._json = Mock(return_value=reply)
                records = []
                backend._record = records.append
                with self.assertRaises(EnvironmentError) as caught:
                    backend._release()
                self.assertEqual(caught.exception.phase, 'release')
                self.assertEqual(caught.exception.receipt, reply)
                self.assertEqual(backend.service_id, 'synthetic_owned')
                self.assertNotIn('released', records)
                backend._json.return_value = {'code': 0}
                backend._release()
                self.assertIsNone(backend.service_id)
                self.assertEqual(records, ['released'])

    def test_setup_stops_reallocation_when_release_is_unconfirmed(self):
        for reply in UNCONFIRMED:
            with self.subTest(reply=reply):
                backend = self.remote()
                created = []
                released = []
                def manager(path, body):
                    if path == '/server/create':
                        name = f'synthetic_{len(created)}'
                        created.append(name)
                        return {'code': 0, 'service_id': name}
                    if path.endswith('/heartbeat'):
                        return {'code': 0}
                    if path.startswith('/server/init_env/'):
                        return {'code': 1}
                    if path.endswith('/release'):
                        released.append(path)
                        return reply
                    self.fail('unexpected synthetic route: ' + path)
                backend._json = manager
                backend.observe = Mock(side_effect=AssertionError('failed setup cannot observe'))
                with patch('harness2.backend.time.sleep'), self.assertRaises(EnvironmentError):
                    backend.reset({'id': 'synthetic'})
                self.assertEqual(created, ['synthetic_0'])
                self.assertEqual(released, ['/leases/synthetic_0/release'])
                self.assertEqual(backend.service_id, 'synthetic_0')
                self.assertEqual(backend.setup_attempts[0]['cleanup'], 'release_unconfirmed')
                backend.observe.assert_not_called()

    def test_initial_renewal_failure_never_initializes_or_marks_ready(self):
        for reply in UNCONFIRMED:
            with self.subTest(reply=reply):
                backend = self.remote()
                records = []
                paths = []
                created = []
                backend._record = records.append
                def manager(path, body):
                    paths.append(path)
                    if path == '/server/create':
                        name = f'synthetic_{len(created)}'
                        created.append(name)
                        return {'service_id': name}
                    if path.endswith('/heartbeat'):
                        return reply
                    if path.endswith('/release'):
                        return {'code': 0}
                    self.fail('initialization must not follow a failed lease renewal')
                backend._json = manager
                backend.observe = Mock(side_effect=AssertionError('failed lease cannot observe'))
                with patch('harness2.backend.time.sleep'), patch('harness2.backend.time.monotonic', return_value=1000):
                    with self.assertRaises(EnvironmentError) as caught:
                        backend.reset({'id': 'synthetic'})
                self.assertEqual(caught.exception.phase, 'lease_renewal')
                self.assertEqual(len(created), 3)
                self.assertEqual(sum(path.endswith('/release') for path in paths), 3)
                self.assertEqual(backend.last_renewal, 0)
                self.assertNotIn('ready', records)
                self.assertIsNone(backend.service_id)
                self.assertTrue(all(row['phase'] == 'lease_renewal' for row in backend.setup_attempts))
                self.assertTrue(all(row['request_detail'] == reply for row in backend.setup_attempts))
                backend.observe.assert_not_called()

    def test_heartbeat_failure_preserves_timestamp_until_confirmed(self):
        for reply in UNCONFIRMED:
            with self.subTest(reply=reply):
                backend = self.remote()
                backend.service_id = 'synthetic_owned'
                backend.last_renewal = 123
                records = []
                backend._record = records.append
                backend._json = Mock(return_value=reply)
                with patch('harness2.backend.time.monotonic', return_value=1000):
                    with self.assertRaises(EnvironmentError) as caught:
                        backend.heartbeat()
                    self.assertEqual(caught.exception.phase, 'heartbeat')
                    self.assertEqual(caught.exception.receipt, reply)
                    self.assertEqual(backend.last_renewal, 123)
                    self.assertEqual(backend.service_id, 'synthetic_owned')
                    self.assertNotIn('ready', records)
                    backend._json.return_value = {'code': 0}
                    backend.heartbeat()
                self.assertEqual(backend.last_renewal, 1000)
                self.assertEqual(records, ['ready'])

    def test_confirmed_lease_keeps_bare_create_id_compatible(self):
        backend = self.remote()
        records = []
        backend._record = records.append
        backend._json = Mock(side_effect=lambda path, body:
            {'service_id': 'synthetic_bare_id'} if path == '/server/create' else {'code': 0})
        image = png()
        backend.observe = Mock(return_value=image)
        with patch('harness2.backend.time.sleep'), patch('harness2.backend.time.monotonic', return_value=1000):
            self.assertEqual(backend.reset({'id': 'synthetic'}), image)
        self.assertEqual(backend.service_id, 'synthetic_bare_id')
        self.assertEqual(backend.last_renewal, 1000)
        self.assertEqual(backend.setup_attempts[0]['status'], 'ready')
        self.assertIn('ready', records)
        backend._release()
        self.assertIsNone(backend.service_id)
        self.assertEqual(records[-1], 'released')


class LocalExecutionReceipts(unittest.TestCase):
    def test_controller_receipt_survives_success_bad_png_or_timeout(self):
        image = png('blue')
        actual = {'status': 'success', 'returncode': 0,
            'output': 'synthetic controller output', 'error': ''}
        plan = ToolGroup('primitive').compile(ToolCall('click', {'x': 10, 'y': 20}), 1920, 1080)
        for mode in ('success', 'bad_png', 'timeout'):
            with self.subTest(mode=mode):
                controller = SimpleNamespace(run_python_script=Mock(return_value=actual))
                observation = Mock(return_value={'screenshot': image if mode == 'success' else b'bad PNG'})
                if mode == 'timeout':
                    observation.side_effect = TimeoutError('synthetic screenshot timeout')
                env = SimpleNamespace(controller=controller, _get_obs=observation,
                    is_environment_used=False, _step_no=0, action_history=[])
                backend = OSWorldBackend(env, pause_seconds=0)
                with patch('harness2.backend.time.sleep'):
                    if mode == 'success':
                        returned_image, receipt = backend.execute(plan)
                        self.assertEqual(returned_image, image)
                        self.assertEqual(receipt['execution_response'], actual)
                    else:
                        with self.assertRaises(EnvironmentError) as caught:
                            backend.execute(plan)
                        self.assertEqual(caught.exception.phase, 'observe_after_execution')
                        self.assertEqual(caught.exception.receipt['execution']['execution_response'], actual)
                        detail = caught.exception.receipt['observation_error']
                        if mode == 'bad_png':
                            self.assertTrue(detail['invalid_screenshot'])
                        else:
                            self.assertEqual(detail['error_type'], 'TimeoutError')
                controller.run_python_script.assert_called_once_with(plan.script)
                observation.assert_called_once_with()
                self.assertEqual(env._step_no, 1)
                self.assertEqual(env.action_history, [plan.script])

    def test_terminal_bad_observation_preserves_step_result(self):
        env = SimpleNamespace(step=Mock(return_value=({'screenshot': b'bad PNG'}, .25, True, {'terminal': 'done'})),
            _get_obs=Mock(side_effect=AssertionError('terminal must use returned observation')))
        backend = OSWorldBackend(env, pause_seconds=0)
        plan = ToolGroup('primitive').compile(ToolCall('finish', {'status': 'done'}), 1920, 1080)
        with self.assertRaises(EnvironmentError) as caught:
            backend.execute(plan)
        self.assertEqual(caught.exception.phase, 'observe_after_execution')
        self.assertEqual(caught.exception.receipt['execution']['execution_response'],
            {'reward': .25, 'done': True, 'info': {'terminal': 'done'}})
        env.step.assert_called_once_with('DONE', pause=0)
        env._get_obs.assert_not_called()

    def test_observation_interrupt_is_not_reclassified_as_environment_failure(self):
        controller = SimpleNamespace(run_python_script=Mock(return_value={'status': 'success', 'returncode': 0}))
        env = SimpleNamespace(controller=controller, is_environment_used=False, _step_no=0, action_history=[],
            _get_obs=Mock(side_effect=KeyboardInterrupt()))
        backend = OSWorldBackend(env, pause_seconds=0)
        plan = ToolGroup('primitive').compile(ToolCall('click', {'x': 10, 'y': 20}), 1920, 1080)
        with patch('harness2.backend.time.sleep'), self.assertRaises(KeyboardInterrupt):
            backend.execute(plan)
        controller.run_python_script.assert_called_once_with(plan.script)


if __name__ == '__main__':
    unittest.main()
