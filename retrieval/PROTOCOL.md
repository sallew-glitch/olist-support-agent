# Review retrieval: evaluation protocol (Phase 2)

Written and committed, together with `retrieval/queries.csv`, before any retrieval run. Neither
file is edited after the first run; any later change is a new, dated section at the end.

## What is searched

Olist review comments with text: 40,950 reviews, in Portuguese, median 53 characters, at most 208.
Each review is indexed as its title and message joined, with no chunking. Exact-duplicate texts stay
in the index (they are real reviews). They are labeled once, and the label applies to every copy.

## The ladder

Each rung returns a ranked top 10 per query.

| Rung | Name | What it does |
|---|---|---|
| R0 | `bm25-en` | SQLite FTS5 BM25 on the English query as typed (the naive baseline) |
| R1 | `dense-en` | multilingual-e5-small embeddings of the English query, cosine similarity |
| R2 | `hybrid-en` | Reciprocal rank fusion (k = 60) of R0 and R1, each cut to its top 100 |
| R3 | `hybrid-pt` | RRF of BM25 on the query translated to Portuguese and R1 |
| R4 | `filtered` | R3 restricted to reviews that meet the query's metadata constraints |
| R5 | `reranked` | R4's top 50 re-scored by a multilingual cross-encoder |

- **R4 and R5 on unfiltered queries:** R4 is identical to R3 for queries without constraints, and R5 still reranks.
- **Query translation:** the Portuguese translations used by R3 to R5 come from Claude Haiku with a fixed
  prompt. They are saved to `retrieval/queries_pt.csv` and committed before the run, and are not
  edited by hand.

## Metadata constraints

The constraints are category, seller, review score and review date. A filtered query lists them in
`queries.csv`. They are checked by script against the database, never by hand:

- **Category and seller:** come through the order's items. An order with several sellers or
  categories counts for each of them (the same attribution as Phase 1's seller stats).
- **Score:** `review_score`, inclusive bounds.
- **Date:** `review_creation_date`, inclusive bounds.

A review that fails a query's constraints is not relevant to that query, whatever its text says.

## Labeling (by hand, blind)

The pool for a query is the union of every rung's top 10. I label each unique text in the pool once.
For each text I see:

- the English query, with its constraints left out
- the original Portuguese text
- an English translation by Claude Haiku

I do not see which rung retrieved the text, its rank, its score, or its metadata. Pool order is
shuffled per query.

**Label rule:**

- `yes`: the review states or clearly describes the situation the query asks about, for the
  reviewer's own order. If the query has two parts (for example "praising fast delivery"), both must
  hold.
- `no`: it does not. This includes hypotheticals ("hope it doesn't arrive broken"), questions, and
  mentions of the topic that say the opposite.
- `unclear`: I cannot decide. It is reported separately and never merged into `yes` or `no`.

The translation is a reading aid only. Where it and the original seem to disagree, I judge the
original and note it. No model judges relevance.

## Metrics

- **Relevant:** label `yes` and the constraints are met. For the main numbers, `unclear` counts as not
  relevant. A second set of numbers counts `unclear` as relevant.
- **Per rung:** hit@1, hit@5, hit@10 and MRR@10, averaged over the 25 queries and reported as raw
  counts too (for example "hit@10 on 19 of 25"). These are also split into unfiltered and filtered
  queries.
- **Latency:** per query on this laptop (CPU only), p50 and p95. Index build time is reported
  separately.
- **No unjudged results:** every rung's top 10 is fully judged, because the pool is the union of all
  top 10s. A rung added after labeling must have its new results labeled before it is reported.

## Limits known in advance

- 25 queries, one labeler, written in English by a non-native reader of the reviews.
- Small differences between rungs will not be meaningful.
- Relevance counted only for texts in the pool: recall is not measured.
- Models run on a CPU laptop, so latency numbers apply to this machine only.
