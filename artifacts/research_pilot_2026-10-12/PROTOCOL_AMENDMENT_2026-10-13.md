# Composition-support alignment before the first training update

The real-store CPU preflight found that the original pilot configuration could
not encode a frozen selected record: ThSe3, reduced atomic-number/count pairs
`((34, 3), (90, 1))`. The crystallographic ingestion domain admits atomic numbers
1–118, while the package's default de novo composition vocabulary is narrower
and excludes thorium. This is a training-support mismatch, not an invalid crystal
or a reason to replace the record. No optimizer update occurred in this preflight.

For this controlled pilot, explicitly set `dng_element_vocabulary` to the same
1–118 vocabulary used by ingestion. Preserve all eight SHA-ranked training
records, the 512-input denominator, all rejection decisions, and every split.
The production defaults remain unchanged. The pilot configuration and checkpoint
manifest must identify the expanded probability support and updated model profile.

This changes the composition distribution's support and its normalization;
composition NLL values must not be directly compared with runs using the narrower
vocabulary as if they were the same probability model. It does not establish
chemical feasibility, radioactive-material suitability, or synthesis safety.

All other physical-domain parameters, floating-point tolerances, positive CFM
endpoint noise, model widths/layers, learning rate, seeds and fixed optimizer-step
budget remain unchanged. Run the real-store preflight and regression tests with
the amended profile before launching the GPU experiment. Retain the failed
preflight evidence. Do not filter or rerank records in response to this failure.
