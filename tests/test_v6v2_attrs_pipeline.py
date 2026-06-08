"""Stage 0 pilot: run build_v6v2_attrs on 5 warmup examples."""
import json
import sys
import subprocess


def test_stage0_writes_5_attr_records(tmp_path):
    """Run the script with --limit 5, verify output file has 5 records."""
    out = tmp_path / "warmup_attrs.jsonl"
    result = subprocess.run(
        [sys.executable, "-m", "scripts.build_v6v2_attrs",
         "--warmup", "/root/AttrHC/cache/crag_warmup_gold.jsonl",
         "--out", str(out),
         "--limit", "5"],
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert out.exists()
    lines = [l for l in out.read_text().splitlines() if l.strip()]
    assert len(lines) == 5
    for line in lines:
        d = json.loads(line)
        assert "qid" in d
        assert "attrs" in d
        assert set(d["attrs"].keys()) == {"entity", "time", "numeric", "geo"}
        for v in d["attrs"].values():
            assert isinstance(v, list)
