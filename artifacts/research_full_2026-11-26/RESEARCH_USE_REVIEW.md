# Full-corpus historical MP20 research-use decision

Date: 2026-11-26. The decision is the owner's; this file records it in the form of
`artifacts/research_pilot_2026-10-12/RESEARCH_USE_REVIEW.md`, the record of the pilot's
approval. It is not a legal opinion, a provider signature, a new licence grant, or an
assertion that the owner owns the source data.

## Decision

Owner, 2026-11-26, recorded in `artifacts/research_2026-10-30/R1_LOG.md` ("Owner decision:
the full MP-20 corpus is approved for training"): "Yes, approve the full MP-20 corpus", in
answer to "Approve the full MP-20 corpus for training, so we can run the standard
benchmark?".

This lifts the 512-row limit of the research training use approved on 2026-10-12/17 to
every row of the frozen CDVAE MP-20 selection of Materials Project at CDVAE revision
`f857f598d6f6cca5dc1ea0582d228f12dcc2c2ea`: 45,229 rows (27,136 in `train.csv`, 9,047 in
`val.csv`, 9,046 in `test.csv`). The stated purpose is the standard benchmark: the
historical random split, all 9,046 test structures, match@1, match@20 and RMSE with the
benchmark's matcher settings, next to the composition-disjoint split.

Instantiate a separate source declaration (`full_cdvae_mp20_source`, record-scope policy
`cdvae-mp20-full-f857f598-v1`) with model-training use ALLOWED, reviewed on 2026-11-26,
for the snapshot `cdvae-f857f598-full-v1`. Keep the unresolved manifest of the bundle
byte for byte; the reviewed manifest differs from it only in that declaration.

Only training use is asserted. Raw redistribution, derived redistribution and commercial
use remain UNRESOLVED; no source data or trained weights are published by this decision.
Downloading any file still needs the owner's explicit approval, naming the file, the
source and the size (same R1_LOG entry).

## Evidence, obligations and limitations

The evidence is the pilot's, unchanged; no new evidence, retrieval or licence fact is
claimed here.

- Source review: `artifacts/mp20_pilot_2026-09-14/SOURCE_REVIEW.md`, SHA-256
  `db9a1cc15d6dcc47d98ef6b83b48ae9ec1b3b4bd30973c645f063937adc586ed`.
- Archived MP staff clarification, 2022-11-14: SHA-256
  `67da73530a0444b2135dcc8aaae869349644a4567da45411cfbbcbb82acbd4b6`.
- Archived CC-BY-4.0 legal text: SHA-256
  `9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411`.
- Frozen curator description:
  https://github.com/txie-93/cdvae/blob/f857f598d6f6cca5dc1ea0582d228f12dcc2c2ea/data/mp_20/README.md
- Obligations, as for the pilot: retain Materials Project and CDVAE attribution
  (Jain et al. (2013), doi:10.1063/1.4812323; Xie et al., arXiv:2110.06197), the CC-BY-4.0
  licence and disclaimer notices, links and a record of transformations; do not imply
  provider endorsement.

As the source review states, Materials Project is the computed-data source and CDVAE the
curator; the structures are ICSD-initialized and DFT-relaxed, not a raw ICSD export; the
original MP database version and record-level licence metadata are unknown. Nothing here
concerns modern MP or GNoME batches or current energetic stability.

## Scientific bounds

- Bundle: every row of the three pinned containers, in file order (train, val, test),
  each record carrying its published partition and its material ID; no row is selected,
  filtered or replaced. The archive validator replays every record against the archived
  containers.
- Compile: the v7 preprocessing policy, STRUCTURE deduplication, every rejection kept in
  the denominator, no refills.
- Splits: the four leakage-free views (composition, prototype, scaffold, element set) and
  the upstream view `upstream-v1`, which keeps the published assignment; a record that
  deduplication merges across partitions goes to test if any of its rows is a test row,
  else to validation, else to train. Per partition, the rows lost to preprocessing
  rejections and to merges are reported, so that a benchmark number states its
  denominator.
