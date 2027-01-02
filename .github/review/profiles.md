# Data-Juicer review profiles

These sections are selected by scope.py. Keep headings stable and include exceptions as well as invariants. Recheck against the revision under review.

## project
Check changed options from recipe through constructor and parent binding to the actual consumer. Respect configured field keys. For new imports, check that optional dependencies stay lazy during operator discovery; even accessing a LazyLoader attribute can trigger import. Use docs/DeveloperGuide.md and data_juicer/ops/base_op.py as references, not reasons to require a rewrite.

## mapper
Follow process_single/process_batched through the framework wrapper. Check that all output columns align and each retained field comes from the right source row. Expansion and deletion are valid for some mappers (e.g. NlpcdaZhMapper); do not require equal input and output counts unless promised. For threshold signals trace missing/failed scores from their producer, fractional units and simultaneous signals, not only isolated branches.

## filter
Follow compute_stats into the keep decision. True retains a row; check interval endpoints, reversed ranges and one decision per row. An iterable mask is valid. Respect reduce=False and NON_STATS_FILTERS (e.g. SuffixFilter). On Ray, check whether projection leaves the predicate all fields it actually reads.

## selector
Trace row identities, not just values. Independently test (1) which row survives when two tied cutoff rows are followed by a better one, and (2) the order fed into any subsequent ranking or slicing. Heap iteration is not sorted. Use the operator's own tie and NaN rules. Check rounding to zero, ratio/count precedence, empty result schema and precision of numeric representations. Do not assume selection preserves input order.

## deduplicator
Check which identity is compared and which representative survives across batches, with and without tracing. Trace limits must not change survivors. Respect reduce=False. Exact document hashes, absent media hashes and media plus text keys have different contracts; do not impose exact matching on approximate operators.

## grouper
Track an interleaved pair of groups across an input boundary, keeping each member aligned with its metadata. Check nested keys and the reverse expansion path if relevant. Do not require identical group order across executors where the tests normalize order.

## aggregator
Check one grouped sample with a mixture of valid and missing metadata. Verify the contributing rows, denominator and preservation of unrelated batch_meta. Some operators update individual Fields.meta entries instead of producing a group summary; do not require both.

## registration
For a new built-in operator, trace recipe lookup to registration and category imports, including default discovery. Distinguish a genuinely undiscoverable operator from an omitted public re-export, a helper or an external plugin. Missing docs or a missing example alone are not functional failures.

## reader
Follow input paths through format inference and filesystem handling. For streaming or fallback reads, count already emitted rows and check for loss or replay. Distinguish configured lenient skipping from a failure of the whole input. Compare directory and file paths only when both are supported.

## execution
Trace staging, finalization and the outer caller. Check a failed shared dependency across all records, a batch combining real and default dimensions, and a late failure after earlier final writes. Verify processed output fields: keeping stats/meta and keeping hashes are separate policies. A sidecar is not the result dataset.

## arrow
Compare physical schemas of two independently built blocks, especially empty then non-empty nested values. Follow nulls and fixed-size lists through the actual reader/writer. Check cached columns and chunked arrays before assuming concatenation, conversion or slicing preserves type and row count.

## ray
Check partition boundaries, worker-local state and behavior with an unknown schema. Follow projected decision columns back to the original table when filtering. Distinguish worker-local resources from shared state. Do not require identical execution plans across local and Ray backends.

## datasets
Check logical indices after select/shuffle, correspondence between nested columns and rows, features of empty outputs and the return wrapper expected by callers. On repeated passes values can be newly materialized objects; check equality rather than assuming identity. For seeded sampling compare the same seed, not just sample size.

## media
After deduplication, caching or skipping an invalid input, align predictions with the original media slots expected by the consumer. Check rank/device, lifecycle of shared decoded resources and stream-relative times where relevant. Do not invent a requirement for one path to represent multiple different files.

## text
For optimized text processing, check actual match boundaries, escaping, adjacent matches, final empty lines and forward progress. Compare a small literal input with the previous behavior. Respect the documented grammar; do not demand a full parser.

## equivalence
If this is only an optimization or refactor, use the old implementation as the oracle. Compare exact output membership, order, precision, reproducibility and failure semantics, not just totals. Exclude intentional behavior changes.

## fix
Verify the corrected case and its nearest previously valid neighbor. Check whether another consumer takes a different path for the same supported input. Do not attribute an unrelated old limitation to this change.

## feature
Trace a realistic opt-in configuration and the existing default through to the final output. Check interactions with other supported options without expecting the new feature to implement undocumented variants.
