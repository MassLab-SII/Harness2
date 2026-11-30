"""Validate episode records before resumption or aggregation."""
from dataclasses import fields
import math
from .config import HarnessConfig


def validate_episode_record(manifest, result, *, allow_synthetic=False, expected=None):
    if not isinstance(manifest, dict) or not isinstance(result, dict):
        raise ValueError('episode manifest/result must be objects')
    for key in ('task_id', 'harness_id', 'task_sha256'):
        if not isinstance(manifest.get(key), str) or not manifest[key]:
            raise ValueError('missing episode identity: ' + key)
    raw_config = manifest.get('config')
    if not isinstance(raw_config, dict) or set(raw_config) != {f.name for f in fields(HarnessConfig)}:
        raise ValueError('episode must contain the complete recorded config')
    config = HarnessConfig(**raw_config)
    if config.id != manifest['harness_id']:
        raise ValueError('harness ID and configuration disagree')
    if any(result.get(key) != manifest[key] for key in ('task_id', 'harness_id')):
        raise ValueError('result and manifest identities disagree')
    provenance = manifest.get('provenance')
    if not isinstance(provenance, dict):
        raise ValueError('episode provenance must be explicitly recorded')
    if not isinstance(provenance.get('model'), str) or not provenance['model']:
        raise ValueError('episode model must be explicitly recorded')
    repeat = provenance.get('repeat', 0) if allow_synthetic else provenance.get('repeat')
    if type(repeat) is not int or repeat < 0:
        raise ValueError('episode repeat must be a nonnegative integer')
    required = ('source_manifest_sha256', 'suite_sha256', 'provider_endpoint_sha256',
                'environment_config_sha256', 'osworld_source_sha256')
    if not allow_synthetic:
        for key in required:
            if not isinstance(provenance.get(key), str) or not provenance[key]:
                raise ValueError('missing report provenance: ' + key)
        if not isinstance(provenance.get('provider_parameters'), dict):
            raise ValueError('provider parameters must be explicitly recorded')
        if provenance.get('reasoning_replay') not in ('provider_fields', 'omit'):
            raise ValueError('reasoning replay policy must be explicitly recorded')
        if not isinstance(provenance.get('provider_request'), dict):
            raise ValueError('provider request settings must be explicitly recorded')
        if not isinstance(provenance.get('completion_judge'), dict):
            raise ValueError('completion judge identity must be explicitly recorded')
    if result.get('status') == 'scored':
        score = result.get('score')
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('invalid scored result')
    if expected is not None:
        for key in ('task_id', 'harness_id', 'config', 'task_sha256'):
            if manifest.get(key) != expected[key]:
                raise ValueError('episode differs from plan: ' + key)
        for key, value in expected['provenance'].items():
            if provenance.get(key) != value:
                raise ValueError('episode provenance differs from campaign: ' + key)
    return config, provenance, repeat
