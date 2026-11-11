import copy
import json
from pathlib import Path

import pytest

from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import sha256
from benchmarks.lmarena_paper.selection import register
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts import run_attrsc_calibration_campaign as campaign


def fixture(tmp_path):
    config = json.loads((Path(__file__).resolve().parents[1] / 'configs/attrsc_lmarena_paper_runtime_v1.json').read_text())
    config['protocol_id'] = 'attrsc_lmarena_paper_ai_audit_v2'
    config['evaluation'] = {'model': 'gpt-6.1-terra', 'reasoning_effort': 'high',
                            'evaluation_reference': 'ai_terra', 'audit_reference_kind': 'ai_terra'}
    source = type('Source', (), {'verification': {'dataset_manifest_sha256': 'synthetic-only'},
                                 'order': lambda self, split, seed: [seed]})()
    reg_path = tmp_path / 'registration.json'
    reg = register(source, config, reg_path)
    frozen = tmp_path / 'frozen_src'
    frozen.mkdir()
    manifest = tmp_path / 'source-manifest.json'
    atomic_json(manifest, {'files': {}, 'source_id': content_id({})})
    jobs = [{'method': m, 'config_id': cid, 'parameters': p, 'seed': seed, 'split': 'calibration', 'purpose': 'formal',
             'order_sha256': reg['orders'][f'calibration:{seed}'],
             'output': str(tmp_path / 'calibration' / m / cid / f'seed-{seed}')}
            for m, grid in reg['configurations'].items() for cid, p in grid.items() for seed in (142, 143, 144)]
    queue = {'registration_candidate': str(reg_path), 'registration_id': reg['registration_id'],
             'implementation_sha256': reg['implementation_sha256'], 'dataset_manifest_sha256': reg['dataset_manifest_sha256'],
             'frozen_source': str(frozen), 'frozen_source_manifest_sha256': sha256(manifest), 'jobs': jobs}
    queue['queue_id'] = content_id(queue)
    return queue, reg


def rehash(queue):
    queue['queue_id'] = content_id({k: v for k, v in queue.items() if k != 'queue_id'})


def test_exact_full_queue_and_missing_baseline_rejected(tmp_path):
    queue, reg = fixture(tmp_path)
    assert campaign.validate_plan(tmp_path, queue) == reg
    queue['jobs'] = [j for j in queue['jobs'] if j['method'] != 'mvr_cache_online']
    rehash(queue)
    with pytest.raises(ValueError, match='registered grid'):
        campaign.validate_plan(tmp_path, queue)


def test_test_split_and_old_output_prefix_cannot_enter_calibration(tmp_path):
    queue, _ = fixture(tmp_path)
    changed = copy.deepcopy(queue)
    changed['jobs'][0]['split'] = 'test'
    rehash(changed)
    with pytest.raises(ValueError, match='differs'):
        campaign.validate_plan(tmp_path, changed)
    changed = copy.deepcopy(queue)
    changed['jobs'][0]['output'] = str(tmp_path / 'old-pilot-prefix')
    rehash(changed)
    with pytest.raises(ValueError, match='differs'):
        campaign.validate_plan(tmp_path, changed)


def test_acceptance_flag_without_raw_evidence_cannot_start(monkeypatch, tmp_path):
    _, reg = fixture(tmp_path)
    flag = {'status': 'ACCEPTED', 'acceptance_issued': True, 'registration_id': reg['registration_id'],
            'implementation_sha256': reg['implementation_sha256'], 'checks': {}}
    flag['acceptance_id'] = content_id(flag)
    monkeypatch.setattr(campaign, 'read', lambda path: flag)
    with pytest.raises(ValueError, match='global evidence incomplete'):
        campaign.validate_acceptance(tmp_path, reg)
    assert not (tmp_path / 'calibration').exists()


def test_changed_source_blocks_unchanged_queue(tmp_path):
    queue, _ = fixture(tmp_path)
    (tmp_path / 'source-manifest.json').write_text('{"files": {"changed.py": "bad"}}')
    with pytest.raises(ValueError, match='manifest changed'):
        campaign.validate_plan(tmp_path, queue)
