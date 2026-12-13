# Data verification

`make verify-data` proves that the training data a config selects is complete and equals a recorded
inventory. It runs on CPU, reads chunk metadata sidecars (no payload loads unless asked), never writes
into a data directory and exits non-zero on any problem. It is the check to run on a machine whose data
was rebuilt or copied, before any training or batch-plan check.

```bash
# Record the inventory of this machine once (refuses an existing file and a path inside the data root).
make verify-data CONFIG=<config> WRITE_EXPECTED=<new yaml> [REPORT=<new json>]

# Check another machine against it.
make verify-data CONFIG=<config> EXPECTED=<yaml> [REPORT=<new json>] [SEED=<n>] [EPOCHS=<n>]

python -m data_loading.verify_data --config-yaml-path core/<config>.yaml --expected <yaml>
```

`VERIFY_ARGS="--hash --check-payload --workers N --ignore-sizes"` passes extra options. `--hash` reads every
chunk file (hundreds of GB for the full corpora; start it detached), `--check-payload` memory-maps every
chunk file and compares its graph count with the metadata, `--ignore-sizes` skips byte-size comparison.

## What is resolved

The config is resolved as training resolves it: for every enabled domain and split, the `chunk_dir`
prefix is expanded to its sibling `<prefix>_chunk_*` directories (the same function as the loader) and
`chunk_range` selects from them. Inventory is recorded per domain and split. Domains without `splits`
are recorded under the split name `all`. The config must have `multi_domain.enabled: true`.

## Checks

| Finding code | Meaning |
|---|---|
| `unresolved_prefix` | a prefix resolves to no chunk directory |
| `incomplete_build` | an unfinished staging directory (`<chunk>.partial` or `<chunk>.partial-<random>`), a chunk without data file, a builder manifest that is not `complete`, or a failed builder completeness check |
| `chunk_gap` | chunk numbers of a prefix are not contiguous from 0 |
| `metadata_mismatch`, `metadata_unreadable`, `metadata_incomplete` | sidecar counts, atom or edge totals, indices or planned counts are inconsistent or missing |
| `schema_invalid`, `schema_mismatch` | an invalid edge-free schema, or mixed layouts or dataset types inside a split |
| `size_mismatch` | file size differs from the size recorded in the sidecar |
| `duplicate_ids`, `split_overlap` | graph ids repeat inside a split or occur in two splits; the same chunk read by two splits; a sidecar `split` that differs from the config; for builds that split by PDB entry, an entry in two splits |
| `count_disagreement` | the counts a builder reports differ from the counts recomputed from chunk metadata |
| `payload_mismatch`, `payload_unreadable` | with `--check-payload`: a chunk file holds another graph count than its metadata, or cannot be mapped |
| `config_mismatch`, `mismatch`, `chunk_missing`, `chunk_unexpected`, `chunk_mismatch` | differences from the expected inventory |

Builder records. A prefix whose directory holds `<build>_build_manifest.json` is verified with the
completeness check of the builder that wrote it (COCONUT and UniMol builders), and the manifest's per-split
chunk, built, failed and planned counts are compared with sums over every chunk on disk. A prefix with
`<build>_plan.csv` (protein and RNA edge-free builds) is checked chunk by chunk: the planned ids of each
chunk must equal its built plus failed ids. Chunks without any builder record (legacy UniMol chunks) have
no such check; the inventory marks them `build_record: none` and their ids as `unavailable`, so id
disjointness is not tested for them and only chunk-range overlap is.

Counts are never taken from one source only: builder-reported and metadata-recomputed counts are both
recorded and must agree, in the expected file and in every run.

## Expected inventory

`--write-expected` records, per domain and split: the prefix and `chunk_range`, chunks on disk and selected,
graphs, atoms, edges, chunk-file bytes, graphs the config's `max_graph_atoms` would skip, failed graphs,
layout, dataset type, a digest of all sample metadata, and for every selected chunk its own counts, bytes
and metadata digest (plus `payload_sha256` with `--hash`). Builder records add the builder name, status,
digests of the parameters, plan and raw inputs, and the reported and recomputed counts. Paths are stored
as prefix names only; the data root is normalized away from the config digest, so the file is portable.
It is written only when the inventory has no findings. A check compares everything exactly. The digest of
the config's data selection must match, so an expected file belongs to one data selection (one set of
prefixes, ranges and limits); other config settings do not affect it. A malformed or unknown-keyed expected
file is refused. At most 20 chunk-level differences per split are listed; the rest are counted.

## Result line and report

```text
VERIFY_SUMMARY: mode=check config=<file> seed=<n> epochs=0..<n> config_sha256=<16 hex> commit=<12 hex>[+dirty] expected=<file> chunks=<n> graphs=<n> payload=unchecked|counted|hashed findings=<n> status=OK|FAIL
```

`--report <new json>` stores the same result with the full config digest, the data-selection digest, seed,
commit, dirty flag, epoch range `[0, EPOCHS)` (default `max_epochs`), the SHA-256 of the expected file, the
payload check level, every finding and the inventory. Data completeness does not depend on the epoch; the
range states which training window the verified selection is claimed for. Pair the report with a
`check-epoch-plan` result for the same config and seed.

Exit status: 0 no findings, 1 findings, 2 invalid input (bad config, bad expected file, output path exists
or lies inside the data root).

## Limits

- The inventory is trusted: `--write-expected` records what is on the machine that writes it, so an expected
  file proves equality with that machine, not correctness. A file that was never produced from a trusted
  build proves nothing. Payload equality needs a trusted payload hash and `--hash`; `--check-payload` compares
  only graph counts, and the top-level payload level `unchecked` can still hide builder-side hash reads.
- Completeness is relative to the builder record (manifest or plan) and the expected file. Without either,
  a missing trailing chunk is found only when the chunk numbers have a gap. Treat the tool as a production
  gate only with an expected file and a builder record for every selected prefix.
- Training discovery and this tool drop staging directories with one rule (`data_loading/chunk_names.py`);
  training prints a warning, this tool reports `incomplete_build`. A staging directory given directly as `chunk_dir`
  is refused by training (an error) and reported by this tool as `incomplete_build`.
- Metadata-only runs trust the sidecars; a truncated chunk file is found only with `--check-payload`
  (graph count) or `--hash` (against a recorded hash). Hashes compare only for chunk files built
  bit-identically; counts, atoms and edges do not depend on that.
- Graph ids come from the sidecars. Molecule-level splits whose conformers have distinct ids (COCONUT) are
  checked for molecule overlap by the builder's own completeness check, not by this id comparison.
- It does not prove that chunk contents are chemically or geometrically correct; that remains the job of the
  adapter and builder tests.

Code: [`data_loading/verify_data.py`](../../data_loading/verify_data.py); tests:
[`tests/test_verify_data.py`](../../tests/test_verify_data.py).
