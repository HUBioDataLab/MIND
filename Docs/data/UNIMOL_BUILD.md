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

## Source archive

The shards come from the Uni-Mol molecular pretraining archive
`https://bioos-hermite-beijing.tos-cn-beijing.volces.com/unimol_data/pretrain/ligands.tar.gz`:

| Property | Value |
|---|---|
| Size | 123,222,420,920 bytes |
| MD5 (published by the server as object metadata) | `9a67cc90ebf5bddb30b295eabef0b707` |
| SHA-256 (measured) | `b5fa7dc6de7e585f4cdae4f9b3ab66a6a8e148a967ba08bfc2e81085b613a0c7` |
| Members, in order | `ligands/Readme.txt`, `ligands/valid.lmdb` (98,844 rows), `ligands/clean_smi.csv.gz`, `ligands/train.lmdb` (18,837,320 rows, about 160 GB) |

The first record of `valid.lmdb` and the first record of `train.lmdb` each hold 10 conformers (the archive's
Readme says 11). The `smi` value of the first `valid.lmdb` record is a `numpy.str_`; that of the first
`train.lmdb` record is a built-in `str`. These are the observed types of two records only: the reader accepts
any non-empty `str` (a `numpy.str_` is one).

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

**The splits are disjoint as SMILES strings, not as chemical identities.** The split key is the SMILES string, so
two strings that describe the same molecule (stereoisomers, tautomers, charge or salt forms, another atom
order) are different keys and can sit in different splits. A key-level scan of a built corpus (RDKit InChIKeys
of its distinct built SMILES) finds full InChIKeys and connectivity blocks (the first 14 characters of the
InChIKey) that occur in the train split and in the validation or test split; the counts depend on the build
and on which graphs were removed before the scan (for example by a corpus exclusion manifest), so they are not
quoted here and must be re-measured for the build in use. The same SMILES string never occurs in two splits.
The UniMol part of an internal validation or test loss therefore
measures molecules whose SMILES string was not seen in training; it must not be read as a loss on chemically
unseen molecules or as evidence of generalisation to unseen molecules. A split that is disjoint by InChIKey
needs the group key changed to a canonical identity and a new build under a new prefix. `CORPUS=clean` removes the
graphs of an exclusion manifest (downstream validation and test molecules) from every split; it does not remove this
overlap between the internal train and validation or test splits.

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

### The `universal_unimol` chunks

The 200 `universal_unimol_chunk_<k>` chunks (18,653,203 graphs) predate this builder. The code of the
conversion that produced them is not in the repository, and no other copy has been found; this is a statement
about the repository, not something that can be verified from the data.

Every row of four chunks, 0, 1, 100 and 199, was compared with the same row of `train.lmdb` converted by the
builder. The comparison used a range script that is not part of the repository (the shipped `compare-unimol`
samples the first `NUM` samples of a chunk; it does not walk a whole row range or run the permutation check
below), with the builder's filters and conversion. The row ranges covered (half-open, end capped at the number of rows,
`min((k + 1) * 94,187, 18,837,320)`) were:

| Chunk | Raw rows compared | Samples in the chunk | Samples that differ in a field | Rows absent from the chunk |
|---|---|---|---|---|
| 0 | 0 to 94,186 | 15,739 | 12,998 | 78,448 |
| 1 | 94,187 to 188,373 | 93,643 | 76,750 | 544 |
| 100 | 9,418,700 to 9,512,886 | 93,646 | 77,063 | 541 |
| 199 | 18,743,213 to 18,837,319 | 93,585 | 77,135 | 522 |

What this comparison shows, for these four chunks only:

- Every sample of a chunk is found at the row of `train.lmdb` named by its identifier, and no stored sample is
  missing from the rebuild. The samples of chunk 1 are in row order. Chunk 0 holds only the rows 0 to 15,828; the rows 15,829 to 94,186 of
  its range (77,922 rows that rebuild, 436 that fail tokenization in the builder) are not in the chunk. The reason for that unbuilt tail is not known.
- Inside the built part of each chunk, the rows absent from the chunk are exactly the rows that fail
  tokenization in the builder: 544, 541 and 522 rows (about 0.55% to 0.58% of the range) in chunks 1, 100 and
  199, and 90 rows inside rows 0 to 15,828 of chunk 0. The failures are mostly the `g1 node, g2 node`
  assertion of the bond assignment. No row is rejected by the filters. The rows of the unbuilt chunk-0 tail
  are not explained by this.
- Only `train.lmdb` rows were found in these chunks, and no split or shuffle is visible in them. Whether
  all 200 chunks follow the same layout (`train.lmdb` only, row order, no split, no shuffle) has not been
  compared and is an inference from these four chunks and from the total of 18,653,203 graphs.
- No stored field changes shape in any of the four chunks, so the atom and edge counts of every compared
  molecule agree; every difference is in values. The first conformer and the removal of hydrogens were
  checked on a sample of 300 molecules of chunk 1 by matching the stored atom coordinates to the
  coordinates of the first conformer (300 of 300 matched). For all molecules that differ in a field in
  chunks 0 and 199 (90,133 molecules), an atom-order-independent check found the elements and coordinates of
  the atoms, `pos_code`, `entity_idx` and the radius graph (as atom pairs with their distances) equal; the
  other molecules of those two chunks are identical field by field. No such check was run for the differing
  molecules of chunks 1 and 100. Equivalence of the remaining 196 chunks is not established.
- The fragmentation differs: `block_symbols`, `block_idx` and, through them, the atom order and the edge
  indices differ. Counted on chunk 1 over its 93,643 samples, 76,750 (82.0%) differ in at least one stored
  field; this is a difference of representation (field values, atom order). The partition of the atoms into
  fragments differs for a smaller share: 56,458 of the 93,641 samples that could be re-tokenized (60.3%) in
  chunk 1, and 12,190 of 20,000 samples (61%) of chunk 199; a difference in field values need not mean a
  different partition. Fragment counts for chunk 1: its samples store 275 distinct fragment
  strings; 264 of them are multi-atom when parsed with RDKit `sanitize=False` (49 of these 264 cannot be
  parsed standalone with sanitization, so a count made with sanitization gives a different number), and 56
  of the 264 are not strings of the vendored PS_300 vocabulary (the first column of `ps_vocab_300.txt`,
  compared as exact strings). Single-atom strings are not counted here; 10 of the 11 single-atom strings
  of chunk 1 (for example `[Br]`, `[C]`) are also absent from PS_300, and a looser rule that counts every
  string of more than two characters that is not in PS_300 gives larger numbers (69,094 samples with such a
  string; 9,727 samples with a different partition without one). With the definition above, 30,160 of
  the 93,643 stored samples of chunk 1 (32.2% of the 93,641 that could be re-tokenized; the same 30,160
  samples) contain at least one multi-atom string outside PS_300, whereas the builder only produces PS_300
  fragments. Among the 56,458 samples with a different partition, 26,298 contain no multi-atom string
  outside PS_300, so a different vocabulary does not account for all differences. The tokenizer
  configuration that produced the stored chunks is not available.
  A different vocabulary is therefore a likely contributor, not an established single cause.

The builder thus reproduces the molecules, the compared geometry and the counts for the measured chunks, but
not the stored blocks.

`compare-unimol` therefore reports `block_idx`, `block_symbols`, `pos`, `z`, `edge_index` and `edge_attr`
as different for these chunks.

## Tests

[`tests/test_build_unimol.py`](../../tests/test_build_unimol.py) covers the reader (validation, restricted
unpickling, key order), the filters, scan independence from the range size, molecule-level splits, resume,
no-overwrite, the completeness check, the multi-shard numbering and the comparison tool on synthetic LMDB
shards that include a rejected row and a row that fails conversion.
