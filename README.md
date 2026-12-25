# Istmo 1

**Work in progress · Experimental foundation-model pretraining on a 16 GB Apple M4 Mac mini**

Istmo asks a resource-constrained research question: **how much of a looped mixture-of-experts architecture can we preserve while training on consumer hardware, and which optimization choices actually improve learning under that budget?**

Rather than replacing recurrence and sparse expert routing with a dense toy transformer, Istmo reduces width while retaining the Inkling 2 Mini-inspired text layout. The text decoder is initialized from scratch; the inherited vision tower is frozen. The current experiment is text-only.

## Results at a glance

*Status as of December 25, 2026 (07:16 CT). S41 is the sole verified active checkpoint at 44.0M predicted tokens. The full 3M-token native continuation passed all three audited paired quality gates and independent no-save reload; the superseded 41M tensors were retired. S36 cleared the historical overlap hold on December 24. S42 ran to 47M but did not pass the quality gate; no replacement was saved. S43's shorter data-selection diagnostic was positive versus the parent in both arms but inconclusive head-to-head. S44's exact native short prefix failed the quality gate. S45's matched recurrence revival at the current learning rate activated all four controller/query groups, but validation and the gain-only message intervention failed the quality gate; no checkpoint was saved. S46 completed a compute-matched full-window global interleave. Packed loss fell to 5.403859 and all three BPB point estimates improved, but the original-panel lower confidence bound was −7.480789e-7; the strict gate failed. No candidate was saved.*

- **44.0M predicted training tokens**, 172,544 optimizer updates, in the verified active checkpoint.
- **5.408166 packed held-out next-token loss**, down from 5.417252 at 41M and 5.425186 at 38M. S41 improves by 0.002254, 0.002057 and 0.002395 BPB on the three shared audited panels, all with positive paired 95% confidence intervals.
- **Historical 38M controlled comparison:** 5.4252 packed held-out next-token loss versus 5.4383 for the same token budget at a higher learning rate. On two fixed overlap-screened document panels, the lower-rate run also wins by 0.00438 and 0.00474 bits/byte.
- **Local hardware only:** approximately 7.51–7.52 GB peak active MLX allocation in recent checks, approximately 270 training tokens/s in the recent continuation. System memory and swap are measured separately.

![S27 historical verified progress: packed held-out loss across 32M, 35M and 38M tokens, and paired gains for the lower learning rate.](docs/research-results.svg)

[Read the research report](docs/RESEARCH-REPORT.md) · [Machine-readable results](docs/research-results.json) · [Publication readiness](docs/RELEASE-READINESS.md)

**More training is not automatically better.** Sprint 28 reached 41.0M predicted tokens but packed held-out loss worsened from 5.4252 to 5.4289. Its prior-mask paired document evaluation also failed the quality gate; the 41M weights were retired, not promoted. The strongest result so far remains the **controlled learning-rate comparison**, not the absolute loss. A numerical failure mode in BF16 optimizer-state decay is reproducible, but tested repairs were inconclusive or hurt local held-out quality. Sprints 29–34 suggest data-window composition and ordering are more promising than another optimizer tweak. S33 shuffled a fixed 512-chunk tape and improved both prior panels against the parent; S34's independent window reproduced parent gains, but the primary incremental advantage of shuffling was inconclusive. S35 replicated the ordering gain across both prior panels and a new never-scored, partially overlap-screened panel (+0.00116, +0.00156, +0.00151 BPB versus matched chronology). S36 then completed the full 3M-token interleaved continuation: packed held-out loss 5.417252, all three common-mask paired gains positive (+0.002293, +0.004122, +0.001974 BPB), and strict no-save reload passed. Initially the historical overlap gap kept the new checkpoint in quarantine. The later audited comparison cleared the gate and the 41M checkpoint was promoted. S37 completed the 512-update native control. S37R1 corrected the second-arm supervisor identity check and passed guarded model loading and exact forward/routing parity. The first sampled core layer-6 query-projection gradient failed its preregistered tolerance, so the no-save experiment stopped. S38 compared native, naive 24-visit and topology-corrected 24-visit gradients before any update. Both bypasses failed the original tolerance, and a smaller cross-run native gradient difference was also measured. No speedup is established; retain native 48-visit execution. S39 then trained two matched 2,048-update native arms from the 41M candidate. Constant 7.5e-5 beat 1e-4 on all three common masks (+0.000476, +0.000908, +0.000460 BPB); the primary gain was below the predeclared +0.001 adoption threshold. No additional weights saved. S40 replicated the LR comparison on a disjoint 1,952-chunk training window: lower LR's incremental gains were +0.000064, +0.000278 and +0.000015 BPB, with all three confidence intervals crossing zero. The result does not establish a repeatable lower-LR advantage; keep 1e-4 as the reference and prioritize durable continuation. The subsequent historical audit verified 21,783 rows under a 75 MB cap; the stricter masks retain 96, 50 and 123 documents, and all paired gains remain positive.  S41 then continued the verified native stream for 11,764 updates with 1e-4 block-local interleaving, completed all gates, and was promoted at 44M. S42 completed 11,764 updates to 46,998,540 predicted tokens, lowering packed held-out loss to 5.406689. All three common-mask BPB point estimates improved, but the original and secondary paired intervals crossed zero and the reused prospective gain (+0.000899) missed the preregistered +0.001 minimum. No candidate was saved or promoted; the verified 44M parent remains unchanged. S43 tested uniform versus SoftDedup-inspired bounded selection from the cached S42 window at a matched 522,240 targets per arm. Both arms beat the 44M parent on all three common-mask paired intervals; diversity was not decisively better than uniform (+0.000286, −0.000373, −0.000159 BPB, all intervals cross zero). No weights were saved or promoted. S44 replayed the exact initial 2,048 updates of S42 with a verified partial native cursor. Packed held-out loss rose to 5.409587, and all three paired point estimates worsened (intervals cross zero). No checkpoint was saved. The historical S43 uniform arm outperformed S44 at equal targets on all three screened panels (+0.001252, +0.001961, +0.002294 BPB; all positive paired intervals). This favors studying source coverage/order rather than a shorter horizon alone, but does not isolate them. S45's matched recurrence revival at the current learning rate activated all four controller/query groups, but validation and the gain-only message intervention failed the quality gate; no checkpoint was saved. Revival was worse than stock on the original panel (−0.001634 BPB, paired CI [−0.002351, −0.000880]); the natural message term itself was harmful on that panel. No additional loop or controller alteration adopted. S46 completed a compute-matched full-window global interleave. Packed loss fell to 5.403859 and all three BPB point estimates improved, but the original-panel lower confidence bound was −7.480789e-7; the strict gate failed. No candidate was saved. The same-pool comparison against S42 also favored the new order pointwise but all three intervals crossed zero. We retain negative, mixed and interrupted results instead of quietly replacing them.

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
2. Start matched diagnostic arms from identical verified model and AdamW state; pin the input multiset and vary only the intended treatment (e.g., data order or learning rate).
3. Measure fixed-token and, where available, fixed-time quality, as well as throughput, peak MLX allocation and system swap.
4. Require checkpoint integrity, a finite no-save reload update, and overlap-screened paired held-out improvements before retaining a replacement.
5. Preserve the experimental record, retire superseded tensors, and separate in-progress results from validated checkpoints.

The local implementation uses Python and MLX. The source and replay tooling are undergoing release review; the research packet is not an installable model distribution. See [publication readiness](docs/RELEASE-READINESS.md) for the source inventory and reproduction status.

## Scope and limitations

This is a research prototype, not a production assistant. Greedy text still exhibits repetition; a declining next-token loss does not establish useful generation, reasoning, or multimodal performance. There is no matched dense-transformer baseline yet, no independent external replication, and no public weight release represented by this snapshot.

**Next milestone:** retain the 44M parent and test isolated BF16 final-write precision only if numerical parity passes; do not round a failed quality gate into a pass, and reserve a new independent evaluation for 50M. No claim of globally contamination-free or independent evaluation; the panels are reused. See the [sprint ledger](docs/RESEARCH-REPORT.md#31-post-38m-sprint-ledger). A 100M-token count is not itself a success criterion.
