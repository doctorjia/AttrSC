import json

import pytest

from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts.archive_attrsc_paper_run import restore
from scripts.rotate_attrsc_checkpoints import rotate


def run_fixture(tmp_path):
    run = tmp_path / 'run'
    (run / 'checkpoints/generation-000010-fixture').mkdir(parents=True)
    (run / 'worker.lock').touch()
    (run / 'run_manifest.json').write_text(json.dumps({'binding': 'fixture', 'purpose': 'formal'}))
    (run / 'result.json').write_text(json.dumps({'binding': 'fixture', 'status': 'COMPLETE', 'accounting_complete': True}))
    (run / 'trace.jsonl').write_text('actual answer\u2028\n')
    (run / 'checkpoints/current.json').write_text('{"generation":"generation-000010-fixture"}\n')
    (run / 'checkpoints/generation-000010-fixture/arrays.bin').write_bytes(bytes(range(256)) * 100)
    return run


def test_only_checkpoints_rotate_and_restore_is_exact_and_idempotent(tmp_path):
    run = run_fixture(tmp_path)
    archive = tmp_path / 'formal.tar.zst'
    before = (run / 'checkpoints/generation-000010-fixture/arrays.bin').read_bytes()
    result = rotate(run, archive)
    assert not (run / 'checkpoints').exists()
    assert (run / 'trace.jsonl').read_text() == 'actual answer\u2028\n'
    assert rotate(run, archive) == result
    receipt = json.loads(archive.with_name(archive.name + '.json').read_text())
    restore(archive, receipt, tmp_path / 'restored')
    assert (tmp_path / 'restored/checkpoints/generation-000010-fixture/arrays.bin').read_bytes() == before


def test_unknown_new_files_prevent_any_pruning(tmp_path):
    run = run_fixture(tmp_path)
    archive = tmp_path / 'formal.tar.zst'
    from scripts.archive_attrsc_paper_run import archive_run
    archive_run(run, archive)
    (run / 'new-evidence').write_text('do not lose this')
    with pytest.raises(ValueError, match='source changed'):
        rotate(run, archive)
    assert (run / 'checkpoints/current.json').exists()


def test_partial_prune_recovers_without_touching_retained_outputs(tmp_path):
    run = run_fixture(tmp_path)
    archive = tmp_path / 'formal.tar.zst'
    rotate(run, archive)
    pointer = json.loads((run / 'checkpoint-archive.json').read_text())
    pointer['status'] = 'PRUNING'
    atomic_json(run / 'checkpoint-archive.json', pointer)
    (run / 'checkpoints').mkdir()
    (run / 'checkpoints/current.json').write_text('{"generation":"generation-000010-fixture"}\n')
    rotate(run, archive)
    assert not (run / 'checkpoints').exists()
    assert (run / 'trace.jsonl').exists()


def test_corrupt_archive_never_prunes_source(tmp_path):
    run = run_fixture(tmp_path)
    archive = tmp_path / 'formal.tar.zst'
    from scripts.archive_attrsc_paper_run import archive_run
    archive_run(run, archive)
    archive.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='invalid or changed'):
        rotate(run, archive)
    assert (run / 'checkpoints/current.json').exists()
