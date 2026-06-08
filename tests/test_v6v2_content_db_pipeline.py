"""Stage 1 pilot: build ContentDB from 5 warmup qids, verify doc attrs."""
import sys
import subprocess


def test_stage1_writes_content_db_with_attrs(tmp_path):
    db_out = tmp_path / "content_db.pkl"
    result = subprocess.run(
        [sys.executable, "-m", "scripts.build_v6v2_content_db",
         "--warmup", "/root/AttrHC/cache/crag_balanced/warmup_200.jsonl",
         "--crag-bz2", "/root/AttrHC/datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2",
         "--out", str(db_out),
         "--limit", "5"],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, f"stderr: {result.stderr[-2000:]}"
    assert db_out.exists()
    # Load it back
    sys.path.insert(0, '/root/AttrHC')
    from attrhc.retrieval.content_db import ContentDB
    db = ContentDB.load(str(db_out))
    assert len(db) >= 1
    # At least one doc should have attrs in meta
    has_attrs = False
    for doc in db._docs.values():
        if "attrs" in doc.meta:
            assert set(doc.meta["attrs"].keys()) == {"entity", "time", "numeric", "geo"}
            has_attrs = True
            break
    assert has_attrs, "no doc had attrs in meta"
