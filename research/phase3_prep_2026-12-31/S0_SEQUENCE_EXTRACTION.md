# S0 label-free sequence extraction

S0 prepares the per-call placeholder sequences required by 3B and 3E. It reads no outcome field.

1. Stream every primary run with the frozen loaders from `research/scripts/audit_structural_feature_coverage.py`.
2. Apply the frozen operation stream and first-occurrence placeholder assignment.
3. Write `research/manifests/phase3_sequence_table.parquet` with `run_id`, placeholder integer sequence, final call count, and truncation flag.
4. In the same pass, rebuild the frozen 25/50/75/100 feature rows. Require the logical feature-table SHA-256 `b68b87f30f2f31e32507328c5a0d1ff691d63b88e26976741471b9d946b9f113` and all frozen null counts.
5. Pin the new sequence-table byte and logical hashes into Protocols 3B and 3E before either executes.

A mismatch stops preparation. S0 may run before the exploratory protocols are frozen because it is label-free. Its output remains local if it contains run identifiers.
