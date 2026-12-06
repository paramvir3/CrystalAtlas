# Bounded historical MP20 research-use decision

Date: 2026-10-12. Reviewer: Codex engineering review for the user-requested
CrystalAtlas controlled research pilot. This is not a legal opinion, provider
signature, new license grant, or assertion that the user owns the source data.

## Decision

Instantiate a separate source declaration with model-training use ALLOWED for
the already frozen CDVAE MP20 train-only 512-record pilot. Preserve the original
UNRESOLVED manifest byte-for-byte. The reviewed declaration is based on the
affirmative bounded-pilot decision in the archived September 14 source review,
its pinned historical provider clarification, the archived CC-BY-4.0 text, the
frozen benchmark lineage, and the user's October 11 request to begin a small
real-data research experiment. File possession or a passing integrity audit
alone is not the basis for this decision.

The historical review identifies Materials Project as the computed-data source
and CDVAE as curator. The published snapshot describes ICSD-initialized,
DFT-relaxed structures; it must not be represented as a raw ICSD export.
Original MP database version and record-level license metadata remain unknown.
The evidence supports a bounded historical reproducibility experiment, not an
assertion about arbitrary modern MP/GNoME batches or current energetic stability.

Only training use is asserted in the new declaration. Raw redistribution,
derived redistribution and commercial use remain UNRESOLVED; this experiment
does not publish the source data or trained weights. Access on the user's
research GPU host is for this same controlled research use.

## Evidence, obligations and limitations

- Prior engineering review: `artifacts/mp20_pilot_2026-09-14/SOURCE_REVIEW.md`,
  SHA-256 `db9a1cc15d6dcc47d98ef6b83b48ae9ec1b3b4bd30973c645f063937adc586ed`.
- Archived MP staff clarification, 2022-11-14: SHA-256
  `67da73530a0444b2135dcc8aaae869349644a4567da45411cfbbcbb82acbd4b6`.
  https://matsci.org/t/is-it-ok-to-post-snapshots-of-materials-project-structures-on-e-g-figshare-i-e-for-manuscript-reproducibility/45437/2
- Frozen curator description:
  https://github.com/txie-93/cdvae/blob/f857f598d6f6cca5dc1ea0582d228f12dcc2c2ea/data/mp_20/README.md
- CC-BY-4.0: https://creativecommons.org/licenses/by/4.0/ and its separately
  archived legal text. Retain attribution, license/disclaimer notices, links and
  a record of transformations; do not imply provider endorsement.
- Attribution: Jain et al. (2013), doi:10.1063/1.4812323; CDVAE curation by
  Xie et al., arXiv:2110.06197.

The curator README and CC deed were rechecked online October 11. A fresh web
fetch of the historical forum post failed; the preserved hash-bound copy, not
a claimed new retrieval, supplies that evidence. No current MP terms retrieval
or provider-signed permission is claimed. This scope decision can be revisited
if contradictory source evidence appears.

## Scientific bounds

Compile all 512 original records with unchanged production preprocessing and
STRUCTURE deduplication, retaining every rejection and no refills. Preserve
composition/prototype/scaffold/element-set split manifests. Rank a tiny subset
only within a declared training partition, without using losses or quality
outputs to choose records. Use separate composition, cover and geometry phases;
no joint training or large run is authorized by this pilot protocol alone.
Report optimization diagnostics, not a production-readiness or materials-quality
pass. Positive CFM endpoint noise remains part of the objective; exact canonical
partition matches are not a substitute for a physical similarity metric.
