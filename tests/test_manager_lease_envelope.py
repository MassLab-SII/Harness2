"""Actual Manager lease envelope shape, with synthetic IDs and no network."""
from unittest.mock import Mock, patch
import unittest

from harness2.backend import EnvironmentError, RemoteOSWorldBackend, lease_confirmed
from test_benchmark import png


def receipt(state, service='owned'):
    return {'ok': True, 'lease': {'manager_id':service,'kind':'gui_desktop_v1',
        'worker_id':'synthetic_worker','backend_id':'synthetic_backend','state':state,
        'metadata':{'ttl_seconds':7200,'expires_at':999999}}}


class ActualLeaseEnvelope(unittest.TestCase):
    def test_real_shapes_and_explicit_legacy_success(self):
        self.assertTrue(lease_confirmed(receipt('active'),'owned','active'))
        self.assertTrue(lease_confirmed(receipt('released'),'owned','released'))
        self.assertTrue(lease_confirmed({'code':0},'owned','released'))
        self.assertTrue(lease_confirmed({'code':0,**receipt('active')},'owned','active'))

    def test_missing_negative_wrong_identity_state_and_contradictions_rejected(self):
        values=[{}, {'error':'failed'}, {'ok':False,'lease':None}, {'ok':True},
            {'ok':'true','lease':receipt('active')['lease']}, {'code':False},
            {'code':0,'ok':False}, {'code':1,**receipt('active')},
            receipt('active','another_owner'),receipt('released'),
            {'code':0,'lease':None},{'error':'failed',**receipt('active')}]
        for value in values:
            with self.subTest(value=value):self.assertFalse(lease_confirmed(value,'owned','active'))

    def backend(self):
        backend=RemoteOSWorldBackend('http://synthetic.invalid',pause_seconds=0,
            setup_wait_seconds=0,grade_wait_seconds=0)
        backend.client.post=Mock(side_effect=AssertionError('network forbidden'))
        self.addCleanup(backend.client.close)
        return backend

    def test_actual_lease_shape_allows_setup_renewal_and_one_release(self):
        backend=self.backend();paths=[]
        def manager(path,body):
            paths.append(path)
            if path=='/server/create':return {'code':0,'service_id':'owned'}
            if path.endswith('/heartbeat'):return receipt('active')
            if path.endswith('/release'):return receipt('released')
            if path=='/server/init_env/owned':return {'code':0,'data':{}}
            self.fail(path)
        backend._json=manager;backend.observe=Mock(return_value=png())
        with patch('harness2.backend.time.sleep'),patch('harness2.backend.time.monotonic',return_value=1000):
            backend.reset({'id':'synthetic'})
            self.assertEqual(backend.setup_attempts[0]['status'],'ready')
            backend.last_renewal=0;backend.heartbeat()
            self.assertEqual(backend.last_renewal,1000)
            backend.close()
        self.assertIsNone(backend.service_id)
        self.assertEqual(paths.count('/leases/owned/release'),1)
        self.assertEqual(paths.count('/server/create'),1)

    def test_wrong_release_state_keeps_owned_id(self):
        backend=self.backend();backend.service_id='owned';backend._json=Mock(return_value=receipt('active'))
        with self.assertRaises(EnvironmentError):backend._release()
        self.assertEqual(backend.service_id,'owned')


if __name__=='__main__':unittest.main()
