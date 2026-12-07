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

## Implementation notes (2026-11-30, before the first retrieval run)

Recorded after building the index and before any query was run. The rules above are unchanged.

- **Unit of retrieval:** one document per `review_id` with a non-empty message: 40,641 documents.
  The 40,950 above counted CSV rows. 299 reviews cover several orders and appear on several rows, with
  identical text, score and date (checked at build time). Each is indexed once and linked to all of its
  orders.
- **Not indexed:** 1,737 reviews that have a title but no message.
- **Duplicate texts:** 3,925 documents repeat another document's exact text. Under the labeling rule,
  each text is labeled once.
- **Missing metadata:** 488 documents have no seller and 1,068 no category, because their orders have no
  items. They can never satisfy a seller or category constraint.
- **BM25 query form (R0, and the BM25 half of R2 and R3):** the query is lowercased and split into
  word tokens. Each token is quoted, and the tokens are joined with OR, so a document matches if it
  contains any of them. FTS5's default would require every word to match, which is not BM25's usual
  behavior. No stopword list and no stemming. BM25 uses FTS5's default column weights over title and
  message.
- **Embedding model:** `intfloat/multilingual-e5-small`, pinned to Hugging Face commit
  `614241f622f53c4eeff9890bdc4f31cfecc418b3`. The cross-encoder for R5 is pinned the same way when it
  is first downloaded, and its commit is recorded with the run.
- **One-off build cost on this laptop:** embedding all documents took 46 minutes, and the FTS5 index 0.1
  seconds.
- **Read-only access:** FTS5 reads `PRAGMA data_version`. The read-only authorizer now allows that one
  pragma as a read only.
- **R4 filters first:** R4 applies the constraints before ranking. BM25 on the Portuguese query and the
  English dense search each rank only the documents that meet the constraints, take their top 100, and
  are fused with RRF. Filtering R3's fused list afterwards could leave fewer than 10 results.
- **R5 query and model:** R5 scores (Portuguese query, review) pairs with
  `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. The query and the review are in the same language, as
  in the model's training data. R5 sorts by cross-encoder score, and ties keep R4's order.
- **Latency:** each component is timed once per query (BM25, query embedding, dense search, constraint
  lookup, fusion, reranking). A rung's latency is the sum of the components it uses. Query translation
  is done ahead of time and is not included; its API latency is recorded separately.

## Query translation: observation before the first run (2026-11-30)

Haiku translated all 25 queries in 25 calls: 1,656 input + 399 output tokens, an estimated $0.000365,
median latency 677 ms per call. Details are in `retrieval/queries_pt_meta.json`. The translations are
used as returned (no hand edits).

- **Translating the query can choose the wrong word for the domain.** r10 asks about an "invoice".
  Haiku translated it as *"fatura"*, a general word for a bill. Brazilian e-commerce reviews usually
  say *"nota fiscal"* for the invoice that comes with an order.
- **Expectation, written before seeing any results:** BM25 on the Portuguese query (the lexical half of
  R3 to R5) will miss reviews that say "nota fiscal" but not "fatura". Only the dense half and the
  reranker can recover them. If R3 to R5 do worse on r10 than on queries whose translation matches
  review wording, this is a likely cause. It is one query, so it is an example, not a measured effect.
- **Translations are otherwise faithful.** r02 and r22 end with a period, which does not change BM25.
  r16, r20 and r24 share one translation, "A entrega atrasou", as intended: only their constraints
  differ.

## Results (run 2026-11-30, scored 2026-12-07)

Labeling finished before the key was opened: the labels were committed first (`5a0eca2`), then the key and
the run outputs (`d314d78`), whose SHA-256 hashes match those recorded in `cb93860` before labeling began.
Labels: 489 yes, 276 no, 3 unclear across 768 pool items. Scored by `scripts/score_retrieval.py`; full
numbers in `retrieval/results/2026-11-30/` (`metrics.csv`, `per_query.csv`, `latency.csv`). The constraint
check found the same number of qualifying documents per query as the run recorded.

All 25 queries, `unclear` counted as not relevant. Latency is per query on this laptop, CPU only.

| Rung | hit@1 | hit@5 | hit@10 | MRR@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| R0 `bm25-en` | 1/25 | 6/25 | 9/25 | 0.126 | 0.8 | 14.5 |
| R1 `dense-en` | 9/25 | 15/25 | 18/25 | 0.460 | 19.2 | 35.4 |
| R2 `hybrid-en` | 6/25 | 13/25 | 16/25 | 0.360 | 23.6 | 40.1 |
| R3 `hybrid-pt` | 12/25 | 15/25 | 20/25 | 0.549 | 43.0 | 96.1 |
| R4 `filtered` | 21/25 | 23/25 | 25/25 | 0.892 | 50.1 | 143.9 |
| R5 `reranked` | 23/25 | 24/25 | 24/25 | 0.940 | 473.3 | 1031.9 |

Split by query type:

| Rung | Unfiltered (15): hit@1 | hit@10 | MRR@10 | Filtered (10): hit@1 | hit@10 | MRR@10 |
|---|---|---|---|---|---|---|
| R0 | 1 | 9 | 0.211 | 0 | 0 | 0.000 |
| R1 | 9 | 15 | 0.724 | 0 | 3 | 0.064 |
| R2 | 6 | 14 | 0.579 | 0 | 2 | 0.031 |
| R3 | 12 | 15 | 0.853 | 0 | 5 | 0.092 |
| R4 | 12 | 15 | 0.853 | 9 | 10 | 0.950 |
| R5 | 14 | 14 | 0.933 | 9 | 10 | 0.950 |

Observations:

- **Lenient numbers are identical.** The 3 `unclear` items appear only in top-10 lists that already have a
  `yes` at rank 1, so counting them as relevant changes nothing.
- **The English query alone matches little Portuguese text.** R0 returned fewer than 10 results on 18 of
  25 queries. On unfiltered queries, adding BM25-en to the dense search (R2) scored below dense alone (R1).
- **Translating the query helped.** On unfiltered queries, R3 against R2: hit@1 12 against 6, MRR@10 0.853
  against 0.579.
- **Filters explain most of the overall gain.** R0 to R3 ignore constraints, so on filtered queries up to
  10 of their top 10 fail them and cannot count. R4 and R5 apply them and reach hit@10 on 10 of 10.
- **The reranker moved relevant results up but lost one query.** R5 has the best hit@1 and MRR@10, but on
  r04 ("The delivery came later than the promised date") its top 10 has no relevant result, while R3 and
  R4 have one. r04 had only 2 `yes` items in its whole pool.
- **The "invoice" expectation is not tested by these numbers.** On r10, R3 and R4 rank a relevant review
  2nd and R5 ranks one 1st (6 relevant in its top 10). The saved rankings do not separate R3's BM25-pt
  half from its dense half, so whether "fatura" missed "nota fiscal" reviews cannot be told from them.
- **Cost of the reranker:** about half a second per query at p50 and one second at p95, against 50 ms and
  144 ms for R4.

As stated in the limits above: 25 queries and one labeler, so differences of one or two queries (R4 against
R5) are not meaningful, and recall is not measured.
