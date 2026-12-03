# DeepSeek V4.1 prefill input packing

## Problem and investigation

The full V4.1 prefill path receives CPU BF16 embeddings and writes them into
the preallocated full_embedding buffer. The previous implementation first
called prepare_segment_inputs() and then used its row map to select active
rows. This created an intermediate representation and cleared the complete
destination tensor for every chunk, although the full prefill composite only
consumes the packed embedding rows.

The workload that exposed the cost was a single 4,096-token request split into
four 1,024-token chunks. The request uses TP1, DP4 and EP4 on four A5 devices.

## Implementation

PrefillMetadataResources.stage_full() now walks the staged requests in their
existing embedding order. It copies each request's contiguous BF16 rows
directly to its DP partition's destination slice, validates that the copied
rows match the staged counts, and clears only the unused suffix of each
partition. The remaining full-prefill metadata preparation is unchanged.

The row order and request boundaries remain owned by the scheduler. The
implementation preserves the existing full_counts, output-row, page-table
and request-last-row contracts.

## Measurement

The candidate and baseline ran in one process on four A5 devices with the same
preconstructed 4,096-token input. Prefix caching was disabled. One 1,024-token
warmup request was excluded, followed by 0 -> 1 -> 1 -> 0, where 0 is the
previous implementation and 1 is direct packing. Each request generated one
greedy token.

| implementation | packing total | TTFT |
| --- | ---: | ---: |
| baseline, first | 249.78 ms | 1643.46 ms |
| candidate, first | 146.01 ms | 1529.89 ms |
| candidate, second | 146.23 ms | 1515.04 ms |
| baseline, second | 301.90 ms | 1686.01 ms |

Across the two runs per implementation, CPU packing decreased from 275.84 ms
to 146.12 ms on average. TTFT decreased from 1664.73 ms to 1522.47 ms, an
improvement of 142.27 ms or 8.55%. All four requests returned the same token
ID and finish reason.

## Validation and review boundaries

The host-level V4.1 DP4 and DP8 tests cover request placement, counts, output
rows and full-prefill metadata. The four-card measurement validates the
production path with the precompiled full-prefill composite. The reported
performance is from one input and four ordered samples. Multi-request
continuous batching, TP greater than one and asynchronous host/device
overlap are outside this change.
