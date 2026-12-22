# Istmo 1

**Work in progress · Experimental foundation-model pretraining on a 16 GB Apple M4 Mac mini**

Istmo asks a resource-constrained research question: **how much of a looped mixture-of-experts architecture can we preserve while training on consumer hardware, and which optimization choices actually improve learning under that budget?**

Rather than replacing recurrence and sparse expert routing with a dense toy transformer, Istmo reduces width while retaining the Inkling 2 Mini-inspired text layout. The text decoder is initialized from scratch; the inherited vision tower is frozen. The current experiment is text-only.

## Results at a glance

*Status as of December 22, 2026, after Sprint 28 disposition. A 41M-token continuation completed but failed the quality gate; Sprint 27 remains the verified 38M checkpoint. Sprint 29 is a running no-save learning-rate comparison; no results yet.*

- **38.0M predicted training tokens**, 149,016 optimizer updates, with a validated model/optimizer checkpoint and live data-stream reentry.
- **5.4252 packed held-out next-token loss**, versus 5.4383 for the same token budget at a higher learning rate. On two fixed overlap-screened document panels, the lower-rate run also wins by 0.00438 and 0.00474 bits/byte.
- **Local hardware only:** approximately 7.51–7.52 GB peak active MLX allocation in recent checks, approximately 270 training tokens/s in the recent continuation. System memory and swap are measured separately.

![Two verified results: packed held-out loss across 32M, 35M and 38M tokens, and paired gains for the lower learning rate.](docs/research-results.svg)

[Read the research report](docs/RESEARCH-REPORT.md) · [Machine-readable results](docs/research-results.json) · [Publication readiness](docs/RELEASE-READINESS.md)

**More training is not automatically better.** Sprint 28 reached 41.0M predicted tokens but packed held-out loss worsened from 5.4252 to 5.4289. Its prior-mask paired document evaluation also failed the quality gate; the 41M weights were retired, not promoted. The strongest result so far remains the **controlled learning-rate comparison**, not the absolute loss. A numerical failure mode in BF16 optimizer-state decay is reproducible, but tested repairs were inconclusive or hurt local held-out quality. We retain negative results instead of quietly replacing them.

## Model design

| Component | Configuration |
|---|---|
| Text parameters | 513,046,464 |
| Text width | 288 |
| Stored / executed layers | 24 / 48 (6 prelude + 3 × 12 core + 6 coda) |
| Sparse MLP | 128 routed experts; top-8; expert width 144 |
| Attention | 3 query / 1 KV head; head dimension 128; alternating local/full attention by six-layer block |
| Tokenizer | Inkling 2 vocabulary, 201,024 padded entries |
| Vision | Frozen 23-layer, width-1,024 tower and input projector; new width-288 output projector |
| Parameter count (configured) | 823,045,056 including vision and projectors |
| Current stage | Text pretraining; vision alignment, mixed training, and speculative drafter work remain unvalidated |

The model is adapted from the MLX-VLM Inkling 2 implementation (vendored revision `502f350`; MIT notice in the local source tree). This is an experimental derivative, not an official Thinking Machines model or a reproduction of its training recipe.

## Experimental workflow

1. Pin the training source, held-out evaluation and model configuration.
2. Start competing optimizer arms from identical verified model, AdamW state and ordered input tape.
3. Measure fixed-token and, where available, fixed-time quality, as well as throughput, peak MLX allocation and system swap.
4. Require checkpoint integrity, a finite no-save reload update, and overlap-screened paired held-out improvements before retaining a replacement.
5. Preserve the experimental record, retire superseded tensors, and separate in-progress results from validated checkpoints.

The local implementation uses Python and MLX. The source and replay tooling are undergoing release review; the research packet is not an installable model distribution. See [publication readiness](docs/RELEASE-READINESS.md) for the source inventory and reproduction status.

## Scope and limitations

This is a research prototype, not a production assistant. Greedy text still exhibits repetition; a declining next-token loss does not establish useful generation, reasoning, or multimodal performance. There is no matched dense-transformer baseline yet, no independent external replication, and no public weight release represented by this snapshot.

**Next milestone:** compare against a matched-compute baseline on genuinely fresh, pre-registered text and generation evaluations, rather than treating 100M tokens alone as a success criterion.
