import fcntl
import json
from pathlib import Path

import pytest

from scripts.archive_attrsc_paper_run import archive_run, restore, safe_name


def fixture(tmp_path, purpose='formal', status='COMPLETE'):
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'worker.lock').touch()
    (run / 'run_manifest.json').write_text(json.dumps({'binding': 'fixture', 'purpose': purpose}))
    (run / 'result.json').write_text(json.dumps({'binding': 'fixture', 'status': status,
                                                'accounting_complete': True, 'cursor': 100}))
    (run / 'state').mkdir()
    (run / 'state/model.bin').write_bytes(bytes(range(256)) * 100)
    (run / 'trace.jsonl').write_text('{"answer":"中文\u2028\u0085"}\n' * 100)
    return run


def test_roundtrip_preserves_every_byte_and_original(tmp_path):
    run = fixture(tmp_path)
    output = tmp_path / 'run.tar.zst'
    receipt = archive_run(run, output)
    assert receipt['originals_retained'] and (run / 'state/model.bin').exists()
    assert receipt['archive_bytes'] < receipt['uncompressed_bytes']
    restored = tmp_path / 'restored'
    assert restore(output, receipt, restored)['status'] == 'VERIFIED'
    for path in run.rglob('*'):
        if path.is_file():
            assert path.read_bytes() == (restored / path.relative_to(run)).read_bytes()
    with pytest.raises(FileExistsError):
        archive_run(run, output)
    output.write_bytes(output.read_bytes()[:-1] + b'x')
    with pytest.raises(ValueError, match='checksum'):
        restore(output, receipt, tmp_path / 'corrupt')


def test_active_or_incomplete_run_never_archived(tmp_path):
    run = fixture(tmp_path, status='INTERRUPTED')
    with pytest.raises(ValueError, match='complete formal'):
        archive_run(run, tmp_path / 'incomplete.tar.zst')
    with (run / 'worker.lock').open('r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            archive_run(run, tmp_path / 'active.tar.zst')


def test_engineering_snapshot_explicit_and_links_forbidden(tmp_path):
    run = fixture(tmp_path, purpose='pilot', status='INTERRUPTED')
    receipt = archive_run(run, tmp_path / 'engineering.tar.zst', closed_engineering=True)
    assert receipt['purpose'] == 'pilot' and receipt['run_status'] == 'INTERRUPTED'
    (run / 'escape').symlink_to('/etc/passwd')
    with pytest.raises(ValueError, match='regular files only'):
        archive_run(run, tmp_path / 'linked.tar.zst', closed_engineering=True)


@pytest.mark.parametrize('name', ['../escape', '/root/escape', 'state/../../escape', './trace', 'state//file'])
def test_restore_paths_cannot_escape_or_alias(name):
    with pytest.raises(ValueError, match='unsafe'):
        safe_name(name)
