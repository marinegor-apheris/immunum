"""Pack GenAIRR outputs into the segment-only v2 file train_nat.py reads (--segment-parquet).

    python build_segment_v2.py slim full.parquet slim.parquet     # keep only the columns the segment loss reads
    python build_segment_v2.py pack out.parquet slim1.parquet ...  # concatenate, one run of row groups per population

The v2 file is the v1 genairr.parquet regenerated for every available species x chain pair, now with `tail_aa` (the start of a
constant region after the domain, data/genairr_dataset.py --tail-rate), plus the special populations (`profile` cow_ultralong
and vhh). Row groups hold at most 20,000 rows and never straddle two populations (species, chain, profile): train_nat.py reads
a population from its row groups and holds the last one out for validation. Nothing is numbered: the segments come from
GenAIRR, and the tail's first residue is FR4's IMGT 128 on heavy, TRA and TRG.
"""
import sys

import polars as pl
import pyarrow.parquet as pq

COLUMNS = ["species", "chain", "fwr1_aa", "cdr1_aa", "fwr2_aa", "cdr2_aa", "fwr3_aa", "cdr3_aa", "fwr4_aa", "tail_aa",
           "productive", "stop_codon", "profile"]
ROW_GROUP = 20_000

if sys.argv[1] == "slim":
    pl.scan_parquet(sys.argv[2]).select(COLUMNS).sink_parquet(sys.argv[3])
elif sys.argv[1] == "pack":
    frame = pl.concat([pl.read_parquet(path, columns=COLUMNS) for path in sys.argv[3:]])
    writer = None
    for (species, chain, profile), part in sorted(frame.partition_by(["species", "chain", "profile"], as_dict=True).items()):
        table = part.sample(fraction=1.0, shuffle=True, seed=0).to_arrow()
        writer = writer or pq.ParquetWriter(sys.argv[2], table.schema, compression="zstd")
        for low in range(0, table.num_rows, ROW_GROUP):
            writer.write_table(table.slice(low, ROW_GROUP), row_group_size=ROW_GROUP)
    writer.close()
    print(frame.group_by("species", "chain", "profile").len().sort("species", "chain"))
