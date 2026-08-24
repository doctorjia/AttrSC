"""Deduplicate the vCache_SemBenchmarkLmArena parquet by exact prompt string.

Reads `data/vCache_SemBenchmarkLmArena/train.parquet` and writes a deduplicated
copy (first occurrence of each unique `prompt` string) to
`data/vCache_SBLAClean/train.parquet`.

Run:
    python scripts/dedup_lmarena.py
"""

from __future__ import annotations

import os
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq


SRC = "/root/AttrSC/data/vCache_SemBenchmarkLmArena/train.parquet"
DST_DIR = "/root/AttrSC/data/vCache_SBLAClean"
DST = os.path.join(DST_DIR, "train.parquet")
PROMPT_COL = "prompt"  # the query field in this parquet


def main() -> int:
    os.makedirs(DST_DIR, exist_ok=True)

    pf = pq.ParquetFile(SRC)
    schema = pf.schema_arrow
    total_rows = pf.metadata.num_rows
    num_row_groups = pf.metadata.num_row_groups
    print(f"[dedup] source: {SRC}")
    print(f"[dedup] rows={total_rows}  row_groups={num_row_groups}")

    seen: set[str] = set()
    kept = 0
    dropped = 0

    writer = pq.ParquetWriter(DST, schema, compression="snappy")

    t0 = time.time()
    for rg_idx in range(num_row_groups):
        table = pf.read_row_group(rg_idx)  # full columns for this row group
        prompts = table.column(PROMPT_COL).to_pylist()
        # Build a boolean mask: keep only the FIRST occurrence of each prompt.
        mask: list[bool] = []
        for p in prompts:
            if p in seen:
                mask.append(False)
            else:
                seen.add(p)
                mask.append(True)
        n_keep = sum(mask)
        n_drop = len(mask) - n_keep
        kept += n_keep
        dropped += n_drop

        if n_keep == len(mask):
            # nothing to drop in this row group -> write as-is (no copy needed)
            writer.write_table(table)
        elif n_keep == 0:
            # every row dropped -> skip
            pass
        else:
            mask_arr = pa.array(mask)
            filtered = table.filter(mask_arr)
            writer.write_table(filtered)

        elapsed = time.time() - t0
        print(
            f"[dedup] rg {rg_idx + 1}/{num_row_groups}  "
            f"kept={kept}  dropped={dropped}  "
            f"unique_so_far={len(seen)}  elapsed={elapsed:.1f}s"
        )

    writer.close()

    print()
    print(f"[dedup] done. kept={kept}  dropped={dropped}  unique={len(seen)}")
    print(f"[dedup] wrote: {DST}")

    # Quick sanity check on the output.
    out = pq.ParquetFile(DST)
    print(f"[dedup] output rows={out.metadata.num_rows}")
    return 0


if __name__ == "__main__":
    sys.exit(main())