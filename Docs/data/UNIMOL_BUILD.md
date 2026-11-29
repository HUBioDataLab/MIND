# UniMol build

UniMol chunks are built from the raw Uni-Mol ligand LMDB shards (`train.lmdb`, `valid.lmdb`) by one
recorded command. The builder mirrors the [COCONUT build](DATA_PIPELINE.md#coconut-build): per-reason
counts, molecule-level splits, failures with ids, a manifest and a completeness check that fails the run
when the books do not close.

```bash
make build-unimol INPUT="<train.lmdb> [<valid.lmdb>]" DEST_PREFIX=<new prefix> WORKERS=32
python -m data_loading.build_unimol --verify-only --dest-prefix <prefix>
```

[`data_loading/build_unimol.py`](../../data_loading/build_unimol.py) never overwrites a chunk; an interrupted
run resumes only when its recorded plan, parameters and input digests are identical. The LMDB reader is
[`data_loading/unimol_lmdb.py`](../../data_loading/unimol_lmdb.py).

## Rows and identifiers

- Rows are numbered through the shards in the order of `--input`, and inside a shard in LMDB key order
  (byte-wise: `b"10"` precedes `b"2"`). The identifier of a row is `unimol_<row>`.
- A record is a pickled dict with `atoms` (element symbols, hydrogens included), `coordinates` (a list of
  conformers of shape `(num_atoms, 3)`) and `smi`. Values are read with a restricted unpickler that accepts
  numpy array reconstruction only.
- Only the first conformer is used. Hydrogens (`H`) are dropped before tokenization.
- A row that cannot be decoded (not a restricted pickle, a missing key, a wrong shape, non-finite
  coordinates, an empty `smi`) aborts the build with the shard, row and key. It is never skipped silently.

## Conversion

Heavy atoms, their first-conformer coordinates and `smi` go to the PS_300 tokenizer
([`data_loading/ps_tokenizer`](../../data_loading/ps_tokenizer)), which aligns the SMILES bonds to the
coordinates and returns fragments. Each fragment becomes one block (`block_symbols` holds the fragment
SMILES; atoms follow the tokenizer order, `pos_code` is `sm`, `entity_idx` is 0). The atom groups must
partition the heavy atoms. The graph is then built by `cache_to_pyg.py` with a radius of 5 A and at most
64 neighbours. No explicit bonds are stored: `bond_edge_index` is empty, which the loader treats as "no
explicit bonds".

`UniMolAdapter` (one flat block per molecule, hydrogens kept) is not part of this route.

## Filters

A row is rejected, in this order, when it has no conformer (`no_conformer`), fewer than
`--min-heavy-atoms` heavy atoms (`too_few_heavy_atoms`, default 1) or identical coordinates for all of its
two or more heavy atoms (`degenerate_coordinates`). Each reason is counted and listed with the row in
`<prefix>_rejected.csv`.

A row that passes the filters but fails tokenization or graph conversion (for example an
unsupported element or an inconsistent valence) is dropped and recorded with its id and reason in the chunk
metadata and `<prefix>_failures.csv`. A chunk aborts the run when its failure fraction exceeds
`--max-failure-fraction` (default 0.02). Failures grow with heavy-atom count, so the built set slightly
under-represents large molecules.

## Splits and chunks

A split is assigned per molecule: SHA-256 of `salt:key`, where the key is the SMILES string
(`--molecule-key smiles`, default) or the row identifier (`row`). Rows that share a SMILES, also across
shards, share a split, and the assignment never depends on the row position. Inside a split the rows are
shuffled (`--shuffle-seed`) and cut into `ceil(n / --chunk-size)` balanced chunks (default 95,000 rows, about 200 chunks for the full ligand set). Stereoisomers
or tautomers with different SMILES strings can still fall in different splits. At most 1,000 chunks per split
are supported.

## Books and provenance

`raw rows = rejected + failed + built` must hold exactly, planned chunks must equal built chunks, and every
chunk must hold exactly its planned rows minus its recorded failures. `--verify-only` repeats the check
from the files.

Outputs next to the chunks `<prefix>_{train,val,test}_chunk_NNN/processed/`:

| File | Content |
|---|---|
| `<prefix>_plan.csv.gz` | row, split, chunk, position, molecule hash, conformer index |
| `<prefix>_rejected.csv` | rejected rows with reason and heavy-atom count |
| `<prefix>_failures.csv` | failed rows with split, chunk, id and reason |
| `<prefix>_build_manifest.json` | command, git revision, library versions, parameters, per shard the row count, byte size and content digest (SHA-256 over every key and value, tied to `--scan-range-rows`; the file SHA-256 with `--hash-files`), tokenizer vocabulary hash, plan hash, counts per stage and split |

A config reads the result with fixed splits and no chunk ranges:

```yaml
unimol:
  enabled: true
  splits:
    train: {chunk_dir: <prefix>_train, chunk_range: null}
    val:   {chunk_dir: <prefix>_val,   chunk_range: null}
    test:  {chunk_dir: <prefix>_test,  chunk_range: null}
```

The plan covers every row of the shards (about 19 million for the full ligand set), so the
build process needs several gigabytes of memory for the plan in addition to the conversion workers; each
worker holds one chunk of graphs while converting.

## Comparison with existing chunks

```bash
make compare-unimol INPUT="<train.lmdb>" CHUNKS="<chunk dir> [<chunk dir>]" NUM=100 REPORT=<new json>
```

[`data_loading/compare_unimol_chunks.py`](../../data_loading/compare_unimol_chunks.py) takes the first `NUM`
samples of each chunk, reads the row named by `mol_id` from the shards, converts it exactly as the builder does
and compares it with the stored sample: field set, dtype, shape and values. Differences are reported per molecule
and per field with the count of differing elements, the first differing index and the largest absolute
difference; the exit status is 0 only when everything is identical. Rows that no longer rebuild are listed.
An empty `bond_edge_index` that only the rebuild carries is reported as a note, not a difference.

Row numbers are valid only when `--input` lists the same shards in the same order as the build that produced
the chunks.

## Tests

[`tests/test_build_unimol.py`](../../tests/test_build_unimol.py) covers the reader (validation, restricted
unpickling, key order), the filters, scan independence from the range size, molecule-level splits, resume,
no-overwrite, the completeness check, the multi-shard numbering and the comparison tool on synthetic LMDB
shards that include a rejected row and a row that fails conversion.
