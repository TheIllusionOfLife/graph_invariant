# Harmony evaluation audit · 2026-12-18

The tag `harmony-paper-2026-05-02` points to effd5c3. Its manuscript, figures and
tracked tables describe the original analysis. Preserve those files for provenance.
The local backup includes the five original proposal checkpoints. No new data
release or corrected paper is implied.

## Findings

The original multi-seed runner reused one proposal archive per domain.
Seed changes reran evaluation, not independent proposal generation.
The evaluator masked 20% of each graph after adding proposals. The permutation
depends on graph length. Test triples differed in 38 of 50 domain/seed pairs,
and proposed edges entered test sets eight times. This contradicts the shared
split description in the manuscript. The original Harmony-3 columns reran the
unaugmented DistMult evaluation. They cannot identify a component effect.
The old CLI supplied the full graph to search. Hidden-edge isolation cannot
be certified for old archives. Zero exact hits provide no evidence of novelty.
The original prompt lists entities and relation types, with prior proposals
and failures. It does not directly expose the observed triples.
Graph scoring also loses mathematical conditions written only in the claim.

## Diagnostic replay

Mean Hits@10 over the ten seeds in scripts/run_multi_seed.py, with the original
archived proposals. Fixed replay uses the original graph's 20% queries and
appends only new triples to training. Previously stored baseline and original
Harmony Hits@10 were reproducible in all 50 pairs.

| Domain | DistMult | Original | Fixed replay | Frequency |
|---|---:|---:|---:|---:|
| Astronomy | .2429 | .2429 | .2429 | .3857 |
| Physics | .3667 | .3222 | .3111 | .4556 |
| Materials | .2900 | .3100 | .3400 | .3600 |
| Wikidata Physics | .2537 | .2552 | .2494 | .2858 |
| Wikidata Materials | .3236 | .3360 | .3280 | .3857 |

These are post-hoc diagnostics. No original confidence interval, superiority
claim or interpretation of the ablation carries over. To repeat this diagnostic
use the README multi-seed command with the archived input directories and a
fresh output path. Legacy checkpoints trigger a warning and cannot be used for
hidden-edge backtesting or resumed through the CLI.

## Prospective evaluation

The CLI and factor runs now split the original graph before search. With seed
42, reserve 10% for direct backtesting, then split the rest 80/10/10 for
training, unused validation, and downstream testing (rounded counts). All
entities remain visible. Only training edges enter generation and scoring.
Training graph digests bind the archives to this split. Repeated evaluator
seeds vary initialization on the same test queries. DistMult uses fixed epochs.
All downstream models use the same test edges. Only additions absent from
the original graph are included as auxiliary training edges. Exact recovery
of hidden triples is measured separately. The original seven graphs contain
no repeated identical source/relation/target triples. Deduplicate any new
data before splitting. Do not mix legacy and prospective rows.

A new publication requires fresh searches, independent proposal seeds, actual
ablated searches, and independent testing of the scientific content.

During proposal ranking the internal link score masks a subset of the search
graph only. Both sides of each gain calculation use the original query triples
and entity universe. Duplicate copies of a query are excluded. The structural
components still see the entire proposed mutation.
