# Istmo 1 — Research report

**Research snapshot · 25 December 2026 · Work in progress**

## Abstract

Istmo 1 is a small-hardware foundation-model pretraining experiment that preserves the text-layer layout, recurrent core and sparse routing of an Inkling 2 Mini-derived architecture while scaling the hidden width to 288. On a stock 16 GB M4 Mac mini, the text model reached 43,998,720 scored training tokens and a verified checkpoint at step 172,544. Controlled warm-start comparisons show that reducing the AdamW learning rate from 2e-4 to 1.5e-4 improves two fixed, overlap-screened held-out document panels at matched token count. Precision experiments exposed a reproducible BF16 second-moment decay problem, but candidate fixes did not improve the pre-registered local quality gate. S42 completed a further 3M-token attempt, but its paired quality gate did not pass; no checkpoint was saved and the verified 44M parent remains active. S43's two matched short composition diagnostics both improved all three common-mask intervals versus the 44M parent, but the diversity weighting did not outperform uniform sampling decisively. These are interim engineering and optimization results, not evidence of general-purpose model utility or architectural superiority.

## 1. Research question and setup

Can a recurrent mixture-of-experts architecture be trained with its key text mechanisms intact on a single consumer machine? Which changes buy a measurable improvement per token or per elapsed second?

- **Hardware:** Apple M4 Mac mini, 16 GB unified memory. Python + MLX; BF16 model weights and AdamW optimizer state. Batch size 1, sequence length 256, 255 predicted next tokens per update. Recent runtime peaks about 7.52 GB active MLX memory, which excludes other allocations and OS overhead. The trainer caps the MLX cache at 1 GB and guards startup/runtime swap, memory pressure and disk headroom.
- **Architecture:** 513,046,464 text parameters; 24 stored layers, 48 visits after recurrence; core layers 6–17 (zero-indexed) run three times. Hidden size 288, 128 routed experts (top 8), 144 expert width and 3:1 query/KV heads. Every sixth stored layer is full attention; the others use a 1,024-token local window. The pretrained frozen vision tower and input projector are retained but unused during text pretraining. The configured total is 823,045,056 parameters. No general multimodal claim is made.
- **Data:** [HuggingFaceTB/smollm-corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus), `fineweb-edu-dedup`, pinned revision `3ba9d605774198c5868892d7a8deda78031a781f`. The final shard `train-00233-of-00234` is held out; the training producer excludes normalized exact-document hashes from the original evaluation set. The decoder uses the inherited tokenizer. Training streams the ordered source rather than materializing the full corpus.
- **Attribution:** model layout and pretrained vision source: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) revision `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`; implementation adapted from [MLX-VLM](https://github.com/Blaizzy/mlx-vlm) at `502f350`. The public [pretrain-index](https://github.com/Sudhendra/pretrain-index) informed later optimizer hypotheses. Specific experiments here are local, not replications of published optimizer claims.

## 2. Evaluation design

**Packed held-out loss** is mean next-token negative log-likelihood in nats/token on the original fixed pack. It is not training-batch loss. **Bits per byte (BPB)** is total negative log-likelihood divided by ln(2) and scored text bytes on a document panel; lower is better. Document-paired bootstrap intervals summarize the uncertainty of a difference on the given panel, not across training seeds. A positive “gain” is control BPB minus candidate BPB.

The original panel has 140 documents. A secondary fixed panel has a cumulative exclusion mask after exact training-source overlap audits. In the 35M comparison 89 secondary documents remained; in the 38M comparison 83 remained. For each individual contrast both arms use **the identical mask**. Never compare absolute secondary BPB between these differently masked comparisons.

The S27 audit matched the 2,832 new ordered training rows (32,099–34,930 inclusive of the pinned source), rebuilt the 64 recorded tail chunk hashes and 1,647 carry tokens, and screened exact normalized document hashes/IDs plus near-duplicate signatures over the scored spans. Six additional secondary documents were excluded (including affected co-packed material), leaving 83. The audit recorded 12,076,850 cap-accounted transport bytes. The original 140 remained unchanged. This improves coverage of the recorded suffix; it is not a proof of global decontamination or a new independent panel.

### Acceptance rule

A replacement must have intact weight/optimizer hashes, exact locally reconstructed next batch, a finite guarded unsaved optimizer update, and positive lower bounds on paired BPB gains in both screened panels. The retained parent remains until these gates pass. Live-source reentry is a separate check from reloading the buffered carry. Only one retained checkpoint is required in steady state, two during promotion; diagnostics save no model tensors. Step and token counts report only durable progress for validated rows.

## 3. Verified progress and matched-rate experiments

| Run | Step | Predicted tokens | AdamW LR | Packed loss | Disposition |
|---|---:|---:|---:|---:|---|
| S22 | 125,488 | 31,999,440 | 3e-4 | 5.461121 | Prior verified parent, superseded |
| S25 | 137,252 | 34,999,260 | 2e-4 | 5.441473 | Prior verified parent, superseded |
| S26 | 149,016 | 37,999,080 | 2e-4 | 5.438348 | Not promoted; matched-budget control |
| S27 | 149,016 | 37,999,080 | 1.5e-4 | 5.425186 | Verified parent, superseded |
| S36 | 160,780 | 40,998,900 | 1e-4 | 5.417252 | Verified parent after historical audit, superseded |
| S41 | 172,544 | 43,998,720 | 1e-4 | 5.408166 | **Verified active parent** |
| S42 | 184,308 | 46,998,540 | 1e-4 | 5.406689 | Completed attempt only; quality gate failed, no save |

S25 followed matched 512-update and 1,024-update no-save probes that favored 2e-4 over 3e-4. In the 1,024-update extension, the lower rate improved primary BPB by 0.005833 (95% paired CI 0.004924–0.006557); the secondary panel (92 docs) improved by 0.006283 (0.004932–0.007720), provisional for overlap on the new replay rows. Neither arm wrote weights.

The subsequent S25 durable continuation beat its 32M parent on both overlap-screened panels. S26 and S27 then start from the same S25 parent, consume the same ordered 2,999,820 predicted tokens, and retain the same optimizer moments, data cursor and architecture. The only planned recipe change in S27 is the lower fixed learning rate. The ending data cursor and recent chunk hashes matched. S27 beat both S26 at matched budget and S25 with additional training.

| Contrast | Panel (docs) | Control → candidate BPB | Gain BPB | Paired 95% CI | Docs improved |
|---|---|---|---:|---|---:|
| S25 vs S22 | Original (140) | 1.821121 → 1.814477 | +0.006644 | [0.004215, 0.008491] | 101 |
| S25 vs S22 | Screened secondary (89) | 1.782528 → 1.774255 | +0.008273 | [0.003513, 0.014314] | 66 |
| S27 vs S25 | Original (140) | 1.814477 → 1.809098 | +0.005380 | [0.004243, 0.006589] | 104 |
| S27 vs S25 | Screened secondary (83) | 1.722270 → 1.716348 | +0.005923 | [0.004762, 0.007175] | 68 |
| **S27 vs S26** | **Original (140)** | **1.813481 → 1.809098** | **+0.004384** | **[0.003673, 0.004925]** | **115** |
| **S27 vs S26** | **Screened secondary (83)** | **1.721083 → 1.716348** | **+0.004735** | **[0.004011, 0.005407]** | **75** |

S27's strict local reload reloaded model, optimizer and carry; the next no-save update (step 149,017) had finite loss 4.98827 and changed 1,307 elements in the witnessed query-projection tensor. Peak active MLX allocation was 7.510 GB, no swap growth in that probe. The subsequent S28 continuation separately passed actual live pinned-source reentry at chunk index 149,022 (row 34,931). S28 then completed 160,780 updates / 40,998,900 predicted tokens, with exit code 0 at the planned step limit. Its packed held-out loss worsened from S27's 5.425186 to 5.428927. Its strict local reload passed at step 160,781 (finite loss 4.911893, 805 changed query-projection elements, 7.519 GB peak active MLX allocation, zero swap growth). The corrected offline scorer reproduced the recorded packed loss within 1.78e-9. Despite successful completion and reload, the candidate failed the held-out quality gate.

| S28 vs verified S27 (prior masks; provisional) | Control → candidate BPB | Gain BPB | Paired 95% CI | Docs improved |
|---|---|---:|---|---:|
| Original (140) | 1.809098 → 1.810386 | −0.001288 | [−0.002350, −0.000047] | 64 |
| Prior screened secondary (83) | 1.716348 → 1.716533 | −0.000186 | [−0.001763, +0.001489] | 42 |

The new ordered source suffix (rows 34,931–37,614 inclusive) was **not overlap-audited**, so neither S28 panel is newly screened; the secondary mask is the earlier S27 mask. The original panel's provisional paired interval favored the parent, secondary was inconclusive, and the packed loss worsened. No extra overlap download was warranted for this failed promotion. The candidate's model and optimizer tensors were retired (3,698,607,778 bytes); state, scores and logs were preserved. **S27 is still the sole verified active checkpoint.** A training completion and a resumable save are necessary, not sufficient, conditions for promotion.

S29–S35 use no-save diagnostics from the verified S27 parent, not incremental durable token progress. The active step remains 149,016.

### 3.1 Post-38M sprint ledger

**Cutoff: 24 December 2026, 14:36 CT.** Positive BPB gain favors the candidate; the panel counts are fixed within each contrast. The diagnostic arms do not certify newly audited source overlap. S29/S31/S32/S33/S34 use the original 140-document and prior 83-document secondary masks. Historical controls are not concurrent runs.

| Sprint | Treatment and comparator | Updates per arm | Gain vs comparator, primary / secondary BPB | Gain vs verified parent, primary / secondary BPB | Disposition |
|---|---|---:|---:|---:|---|
| S29 | Constant LR 1e-4 vs 1.5e-4; same tape | 512 | +0.001607 / +0.001597 | −0.003199 / −0.002870 | No-go: both rates regressed vs 38M. |
| S30 | First data-order pilot | 10 before pressure stop | — | — | Interrupted on yellow memory pressure before shuffled arm; no conclusion. |
| S31 | 128 updates at 1e-4 then 384 linear decay to 1e-5 vs historical S29 1e-4 | 512 | −0.001700 / −0.001149 | −0.004899 / −0.004019 | No-go at fixed token budget. |
| S32 | FP32 correction-bias shadow vs historical S29 1e-4 | 512 | +0.000715 / +0.000496 | −0.002485 / −0.002374 | Partial primary gain vs control; secondary inconclusive; no-go vs parent. |
| S33 | Fixed-first shuffled order vs historical S29 chronological 1e-4 | 512 | +0.005789 / +0.005932 | +0.002590 / +0.003062 | Positive screening on both prior panels; no save. |
| S34 | Independent cached window; fixed-first shuffled vs contemporaneous chronology | 512 | +0.000209 / +0.001094 | +0.002472 / +0.003514 | Mixed replication: primary order effect inconclusive. |
| S35 | Disjoint cached window; seeded block-local interleaving vs contemporaneous chronology | 2,048 | +0.001163 / +0.001560 | +0.003726 / +0.004245 | Positive screening on both prior panels and prospective panel; no save. |
| S36 | Full source-reconstructed interleaved continuation vs S27 parent | 11,764 | — | +0.002293 / +0.004122 | 41M candidate saved; third panel +0.001974; strict reload passed; initially quarantined, later promoted after historical audit. |
| S37 | Native 48 vs runtime-only 24 layer visits, same interleaved cached tape | 512 native only | — | +0.001680 / +0.000722 (native vs S36) | Interrupted before second arm; no throughput comparison, no save. |
| S37R1 | Missing 24-visit arm with corrected supervisor identity | 0 verified (first backward reached) | — | — | Forward parity passed; sampled core gradient criterion failed; no save. |
| S38 | Native vs naive and topology-corrected 24 visits, pre-update gradients | 0 optimizer updates | — | — | Both bypasses failed original gradient tolerance; native cross-run differences also measured; no save. |
| S39 | Native 48 visits, constant 7.5e-5 vs 1e-4, matched interleaved tape | 2,048 | +0.000476 / +0.000908 | +0.001924 / +0.001330 | All paired CIs positive for lower LR; primary practical +0.001 threshold missed; no save. |
| S40 | Native 48 visits, disjoint 1,952-chunk interleaved tape, 7.5e-5 vs 1e-4 | 1,952 | +0.000064 / +0.000278 | +0.002123 / +0.000782 | All incremental CIs cross zero; lower LR not adopted; no save. |
| S41 | Full native48 source-reconstructed interleaved continuation vs S36 | 11,764 | — | +0.002254 / +0.002057 | Third panel +0.002395; all gates and reload passed; promoted. |
| S42 | Full native48 source-reconstructed interleaved continuation vs S41 | 11,764 | — | +0.000214 / +0.000943 | Third panel +0.000899; gate failed; no save. |
| S43 | Cached-window diversity-weighted selection vs uniform | 2,048 each | — | +0.000286 / −0.000373 | Third panel −0.000159, all head-to-head CIs cross zero; both arms improved vs parent, no save. |

S33's primary and secondary paired intervals versus the parent were [0.001960, 0.003211] and [0.002331, 0.003821] BPB, respectively; versus the historical control they were [0.005146, 0.006471] and [0.004776, 0.007150]. S34 used a separate 512-chunk input window. Both arms improved versus the parent, but the difference in primary order effects was only +0.000209 (CI [−0.000168, +0.000643]); secondary +0.001094 (CI [0.000450, 0.001726]). The chronological primary endpoint changed from 1.812297 on the S29 window to 1.806835 on the S34 window; the shuffle endpoint changed from 1.806508 to 1.806626. This motivates a data-composition/order hypothesis, not a general claim that shuffling is superior. Earlier stopping and comparable wall times are recorded separately in the JSON. All completed diagnostic arms remained green with no swap growth and saved no model tensors.

**Architecture investigation:** Direct Fermion symmetry teleportation was rejected before training: the actual soft-capped SwiGLU up projection breaks positive homogeneity, so rescaling up/down matrices is not an exact symmetry. This is not evidence that Eigen-SWA generally fails. Separately, raw byte inspection of S27 found all 145 recurrence-controller/query tensors and all 290 corresponding optimizer slots zero. A guarded runtime-only inactive-loop bypass is a candidate throughput experiment, not validated at the 38M checkpoint. The original repeated architecture remains configured and intact; learned recurrence is not established.

**S35 protocol:** 2,048 disjoint cached chunks per arm (522,240 scored targets each); same exact chunk multiset at each 512-update macroblock boundary; constant LR 1e-4; unchanged stock optimizer and model. Chronological control first, followed by seeded four-stripe interleaving within each macroblock. The 1,024-update midpoint is descriptive; terminal horizon is primary. Preregistered older masks of 136 and 82 documents are common to both arms. A new never-scored 140-document panel contains 91,989 scored targets and 403,003 scored UTF-8 bytes. Its parent baseline is 1.6902484 BPB. It was frozen before S35 and partially screened against the cached tape and known training prefix; historical source rows 13,148–34,930 are not fully overlap-screened. Thus this is prospective evaluation, not contamination-free proof. Both arms completed 2,048 optimizer updates and all preregistered flags passed. No checkpoint was saved or promoted. Chronological training took 1,928.85 seconds; interleaved training 1,903.43 seconds (active training time, not total wall time). Peak MLX allocation was 7.520 GB, both arms remained green with zero swap growth.

| S35 terminal panel | Parent BPB | Chronology BPB | Interleave BPB | Gain vs chronology (paired 95% CI) | Gain vs parent (paired 95% CI) |
|---|---:|---:|---:|---|---|
| Original (136) | 1.806086 | 1.803524 | 1.802360 | +0.001163 [0.000609, 0.001875] | +0.003726 [0.003023, 0.004623] |
| Secondary (82) | 1.717543 | 1.714859 | 1.713298 | +0.001560 [0.000928, 0.002189] | +0.004245 [0.003373, 0.005145] |
| Prospective (140) | 1.690248 | 1.687615 | 1.686108 | +0.001507 [0.000968, 0.002049] | +0.004141 [0.003495, 0.004772] |

At the descriptive 1,024-update midpoint, gains versus chronology were +0.001866 and +0.002543 BPB on the two prior panels. The prospectively frozen panel was first scored in S35, but it is now a selection panel, not an untouched final test for S36. The result supports testing the same interleaving recipe in a longer durable candidate, with a separate source-cursor and overlap proof. It does not establish a broad distribution-independent advantage.

**S36 durable continuation:** The full 11,764-chunk canonical source window was reconstructed from pinned source and the S27 carry with 15,268,200 cap-accounted wire bytes (32 MB cap, 18 requests, no retries), including 2,684 source rows 34,931–37,614. The first 4,000 cached chunks, archived final 64 hashes, exact 1,032-token final carry and source reentry were verified before training. Every chunk was consumed once by the S35 block-local four-stripe interleaving; the last 500 chunks used 125-chunk stripes. The native architecture and AdamW state were retained, LR 1e-4. Training completed 11,764 updates (2,999,820 targets) in 10,921.32 active-training seconds, reaching step 160,780 and 40,998,900 predicted targets. Packed loss fell from S27 5.425186 to S36 5.417252. All 12,225 recorded guard observations were green; zero swap growth, peak 7.520 GB MLX. The candidate's tensor hashes and native cursor matched; independent guarded no-save reload executed step 160,781 with finite loss 4.861261 and zero swap growth. The original active pointer was unchanged.

| S36 common frozen mask | S27 BPB | S36 BPB | Gain (paired 95% CI) | Improved documents |
|---|---:|---:|---|---:|
| Original (126) | 1.789604 | 1.787311 | +0.002293 [0.001269, 0.003345] | 83 |
| Secondary (68) | 1.730214 | 1.726092 | +0.004122 [0.002997, 0.005452] | 56 |
| Reused prospective (139) | 1.693650 | 1.691676 | +0.001974 [0.000975, 0.002983] | 84 |

The mask was sealed before S36 scoring using prior exclusions and exact/partial overlap checks on the reconstructed suffix, including conservative co-packed exclusions. All three paired document bootstrap intervals favor the candidate (5,000 replicates, seed 20261221). These values cannot be compared directly with S35's differently masked panels. S36 is a successful longer continuation, not an isolated order-only causal comparison at the full horizon. The earlier prospective panel was reused for selection and historical rows 13,148–34,930 are not fully screened. At that time S36 was a resumable, quarantined candidate, not a promoted checkpoint or contamination-certified final evaluation; S27 remained the active parent until the later historical audit below. No fresh source fetch occurred on strict reload: the next buffered batch was verified against the previously reconstructed native cursor.

**S37 compute-efficiency diagnostic (interrupted):** Both configurations passed initial exact hidden-state and normalized routing-count/sign parity. The native 48-visit control completed 512 matched updates (130,560 targets, LR 1e-4) in 475.09 training seconds (274.81 targets/s, median step 0.9255 s after warmup). All 970 guard observations green, peak MLX 7.520 GB, zero swap growth; all 145 recurrence weights/gradients and 290 optimizer slots remained zero at sampled checks. Both model checkpoints and the active pointer remain unchanged. The second-arm admission found green pressure, 8.767 GB reclaimable RAM, 394.75 MB swap and 57.306 GB disk, but incorrectly flagged the experiment's own caffeinate supervisor as a competing process. Admission failed before the 24-visit arm loaded a model. No matched throughput or quality effect can be inferred.

| S37 native control vs S36, common masks | S36 BPB | Native BPB | Gain (paired 95% CI) |
|---|---:|---:|---|
| Original (123) | 1.792969 | 1.791289 | +0.001680 [0.000826, 0.002566] |
| Secondary (68) | 1.726092 | 1.725370 | +0.000722 [-0.000203, 0.001517] |
| Reused prospective (138) | 1.688789 | 1.687105 | +0.001684 [0.001049, 0.002305] |

This is a control-only, no-save result. The secondary gain is inconclusive and the historical source gap remains unresolved. A proper comparison must preserve the exact matched tape, original 48-visit evaluation, immutable parent, and existing memory and process guards while distinguishing the run's own supervisor from unrelated processes.

**S37R1 supervisor repair and backward test:** The missing 24-visit arm was retried from the exact same quarantined 41M candidate with the original tape, masks, native control receipt and sampled first-gradient witnesses pinned. The launcher now uses a direct supervisor and a PID-bound caffeinate helper, preserving detection of unrelated competing processes. Three green admission samples (7.936–7.944 GB reclaimable memory, zero conflict), runner identity proof, exact model/optimizer restore (1,139/1,436 slots), and exact initial hidden-state and normalized routing-count/sign parity all passed. With the first update in memory, the sampled gradient witness for `language_model.model.layers.6.self_attn.q_proj.weight` failed the preregistered NumPy allclose criterion (rtol 0.001, atol 0.000001). The arm stopped with exit 1 before any verified training-progress event or evaluation; the failed witness was not persisted, so the magnitude and cause are unquantified. No checkpoint was written; both retained checkpoints, model/optimizer hashes, and active pointer remain unchanged. Forward equivalence does not establish training equivalence. No 24-visit throughput or held-out quality verdict is available; retain the native 48-visit architecture, and do not weaken the equivalence criterion to treat this as a success.

**S38 topology-preserving backward diagnostic:** The original bypass used a shared-input normalization path where the native final core pass uses separate Q/K/V normalization and message-controller branches. The corrected runtime-only candidate forced that final-pass topology with synthetic zero messages in dormant core layers while retaining all parameter tensors. Three forward/backward paths (native 48, naive 24, corrected 24) ran on an identical first input from the same pinned 41M parent, before any optimizer update. All reproduced loss 4.861260890960693, exact hidden state, normalized expert-routing counts and bias correction signs; 145 recurrence gradients were zero in all three paths. The original elementwise tolerance (rtol 0.001, atol 0.000001) was unchanged. Across 89,856 representative scalars from 717 trainable leaves, naive versus native failed 10,841 (maximum absolute difference 0.000076294), corrected versus native failed 11,093 (maximum absolute difference 0.000122070). On the fully compared layer-6 query projection (110,592 elements), 12,472 and 13,896 respectively failed. A fresh native backward also differed from the archived native witness on 14 of 128 layer-6 samples (max absolute difference 0.000002861), demonstrating that the cross-run criterion has a nonzero repeatability floor. This does not establish the bypass as intrinsically wrong, nor does it justify weakening the gate; the topology change alone did not achieve the prespecified parity. The diagnostic recorded the quantitative differences before stopping with exit 1, zero optimizer updates, all 11 guards green, zero swap growth and peak MLX 7.519 GB. Both retained checkpoints and the active pointer were unchanged. No speed/quality adoption; use the native 48 visits. Do not claim an architectural failure from the cross-run mismatch alone.

**S39 matched native learning-rate diagnostic:** Both arms independently restored the exact S36 41M candidate and AdamW moments; both used the identical 2,048 cached source chunks (522,240 scored targets), interleaved in four 512-chunk macroblocks, no architecture changes. The single treatment was constant LR 7.5e-5 versus 1e-4. Each completed all 2,048 updates; exact first loss 4.861260890960693, training seconds 1,903.29 / 1,910.16, 2,505 green guard readings per arm, zero positive swap growth, peak MLX 7.520 GB. Both retained checkpoints were hash-verified unchanged. The original summary writer failed converting a NumPy boolean after both arms exited 0 and all scores were recorded. A separate CPU-only recomputation matched the persisted paired values exactly and wrote a complete corrected scalar receipt; no retraining.

| S39 shared mask | S36 BPB | 1e-4 BPB | 7.5e-5 BPB | Gain lower vs baseline (95% paired CI) | Gain lower vs S36 (95% paired CI) |
|---|---:|---:|---:|---|---|
| Original (123) | 1.792969 | 1.791521 | 1.791045 | +0.000476 [0.000033, 0.000929] | +0.001924 [0.001094, 0.002709] |
| Secondary (68) | 1.726092 | 1.725671 | 1.724762 | +0.000908 [0.000364, 0.001434] | +0.001330 [0.000556, 0.002043] |
| Reused prospective (138) | 1.688789 | 1.687393 | 1.686933 | +0.000460 [0.000088, 0.000839] | +0.001855 [0.001167, 0.002519] |
| Prespecified partial-history sensitivity (133) | 1.692945 | 1.691656 | 1.691184 | +0.000471 [0.000087, 0.000848] | +0.001761 [0.001085, 0.002465] |

The 1e-4 baseline also improves against S36 on original (+0.001448, CI [0.000613, 0.002270]) and reused prospective (+0.001395, CI [0.000649, 0.002112]); secondary +0.000421 is inconclusive (CI [-0.000498, 0.001293]). Lower LR passes all three statistical directional tests versus both baseline and S36, but the preregistered primary practical gain threshold +0.001 is missed. Do not adopt or claim a durable gain. A disjoint 1,952-chunk replication can test window dependence without downloading or saving; the independent historical overlap gap and native source-cursor requirements are unchanged.

**S40 disjoint-window learning-rate replication:** Both native 48-visit arms restored the exact S36 41M candidate and AdamW state, then trained on the same 1,952 cached chunks (497,760 predicted targets each) disjoint from the S39 training window. The ordered tape consists of three 512-chunk four-stripe macroblocks plus a 416-chunk tail; first input and pre-update loss 6.903835773468018 were identical. Both arms exited 0, with 1,824.26 / 1,821.43 training seconds, 2,409 green guard observations per arm, zero swap growth, peak MLX 7.520 GB, and byte-identical retained checkpoints and active pointer. The corrected atomic scalar writer completed successfully. The training window is disjoint, but the held-out test panels are reused with a shared frozen window-specific mask; this is not a fresh independent evaluation.

| S40 shared mask | S36 BPB | 1e-4 BPB | 7.5e-5 BPB | Gain lower vs baseline (95% paired CI) | Gain lower vs S36 (95% paired CI) |
|---|---:|---:|---:|---|---|
| Original (122) | 1.791766 | 1.789707 | 1.789643 | +0.000064 [-0.000358, 0.000523] | +0.002123 [0.001231, 0.002979] |
| Secondary (68) | 1.726092 | 1.725587 | 1.725309 | +0.000278 [-0.000260, 0.000784] | +0.000782 [-0.000288, 0.001798] |
| Reused prospective (137) | 1.689240 | 1.687266 | 1.687252 | +0.000015 [-0.000400, 0.000434] | +0.001988 [0.001254, 0.002691] |
| Partial-history sensitivity (132) | 1.693431 | 1.691440 | 1.691445 | -0.000005 [-0.000386, 0.000401] | +0.001986 [0.001292, 0.002751] |

All three incremental point gains favor lower LR, but all paired intervals include zero and the primary gain misses the +0.001 practical threshold. Separate partial-history sensitivity is effectively tied. Both rates favor continuation over S36 on original and reused prospective panels, while secondary remains inconclusive. S39's statistically positive directional result did not replicate as a decisive advantage on this disjoint window. Retain 1e-4 as the reference; no save, cursor advancement or promotion. At S40 completion the historical overlap gap remained unresolved; the subsequent independent audit below closed that source-row gap. Scalar receipt SHA-256: `b1fea925fcb13c0192f52e75c364db3362ddb673a8d9baff1d2a78758048372c`.

**S36 historical overlap resolution and promotion (after S40):** A one-pass pinned-source audit read rows 13,148–34,930 inclusive, checking each of 21,783 ordered IDs and normalized source hashes. All six previously recorded ordered ID/hash sequence digests matched. Exactly 45 unique byte ranges (44 ID/text columns across groups 13–34 plus footer) were read with 66,752,563 payload bytes, 67,967,673 cap-accounted transport bytes of 75,000,000 allowed, 90 HTTPS requests including redirects, and zero retries. This closes the prospective panel's documented historical source-row gap when joined with the previously screened prefix and reconstructed S36 suffix. The earlier prefix and later bridge/suffix use documented but not identical near-overlap criteria; do not generalize to uniform token-13 coverage, a globally contamination-free dataset, or an independent held-out evaluation. The new bridge was screened using source-only ID, normalized hash, token/word passage and five-gram containment criteria; prior exclusions retained and co-packed flags expanded. No model was loaded or trained. The same six persisted score files were hash-verified and recomputed on common masks with 5,000 paired bootstrap replicates, seed 20261221.

| Audited S27 → S36 panel | Documents | Parent BPB | Candidate BPB | Gain BPB (95% paired CI) |
|---|---:|---:|---:|---|
| Original | 96 | 1.767290 | 1.764980 | +0.002310 [0.001139, 0.003534] |
| Secondary | 50 | 1.701111 | 1.697295 | +0.003815 [0.002522, 0.005356] |
| Reused prospective | 123 | 1.694218 | 1.692259 | +0.001959 [0.000926, 0.003071] |

The separate union with existing local-history sensitivity flags removed zero further documents and preserved these results. All confidence intervals favor S36 and the prospective gain clears +0.001. With the prior strict no-save reload and exact physical model/optimizer hashes verified, S36 became the sole active checkpoint at step 160,780 (40,998,900 predicted tokens). The pointer was changed atomically and verified before retiring only the superseded S27 model/optimizer tensors (3,698,607,778 bytes); all historic state, logs, scores and source evidence retained. Strict reload demonstrates buffered next-batch replay, not a new live-source fetch. Audit SHA-256 `9891e54f8a3742092481abf48dafd2cc667fdebedc5f3090fe6042f42d1d74ad`; paired receipt `0b4362bc59d68f5b31001de2d549abbbad97f0689bb081c5da83361ffca8473f`; promotion receipt `6731aaaced3ff2d384bab9674c58212408323217ebac212b5284beab009a5bac`.

**S41 durable continuation and verified promotion:** Exact pinned-source reconstruction read 2,658 consecutive rows 37,615–40,272 and reproduced the first 4,000 archived chunks byte-for-byte, then reconstructed a native iterator state with a 16-token carry. An independent restored local native iterator verified the real next source row 40,273 and exact next chunk. Actual transport was 15,789,565 of 32,000,000 allowed bytes, 9 unique ranges including footer, 18 requests including redirects and no retries. The pre-score common mask retained 96 original, 50 secondary and 122 reused prospective documents, preserving historical and conservative local-window exclusions. The trainer restored model and AdamW state exactly, trained native 48 visits with constant 1e-4 and deterministic four-stripe block-local interleaving for 11,764 updates (2,999,820 predicted targets), first loss 4.861260890960693. Training took 10,974.78 seconds, exit 0; 12,225 green guard observations, zero swap growth and peak MLX 7.520 GB. Packed held-out loss 5.408166 versus 5.417252 at S36.

| S41 shared audited mask | Parent BPB | Candidate BPB | Gain BPB (95% paired CI) | Improved docs |
|---|---:|---:|---|---:|
| Original (96) | 1.764980 | 1.762726 | +0.002254 [0.001160, 0.003292] | 63 |
| Secondary (50) | 1.697295 | 1.695238 | +0.002057 [0.000843, 0.003253] | 34 |
| Reused prospective (122) | 1.690814 | 1.688419 | +0.002395 [0.001629, 0.003168] | 90 |

All paired gates passed and prospective gain exceeded +0.001. One end-only candidate was saved. An independent CPU verifier originally had its acceptance block incorrectly nested in the panel loop; the original was preserved and a dedent-only corrected copy independently reproduced every paired statistic and verified the actual model/optimizer hashes and exact native source cursor. No retraining. The strict independent reload processed the exact proven next chunk with loss 4.931139945983887 at step 172,545, unsaved, peak MLX 7.510 GB, zero swap growth. This is a source-reconstructed next-batch proof, not a separate live network-stream fetch. S41 was atomically promoted at step 172,544 (43,998,720 predicted tokens); superseded S36 model and optimizer only were retired (3,698,607,778 bytes), all state and evidence retained. Panels remain reused and do not certify generalization or contamination-free data. Result SHA-256 `1ebea7d7ad10e8a00779f8e8587ca12cfcbbeb92c2e39ca17ace6a4cfa50ba22`; terminal receipt `6c2862a680d6252f2d2f36860e9ed9b69100970bb88f83b62613eda6b802c3d3`; strict reload `e400812c0121045707f857a59a4e2ff830956705b9587d3fc47e4ef6d7110243`; promotion `a9e8073adca102f066226663fa82e1ae68613ac397d796380083b6b6ca30608c`.

**S42 durable continuation — completed, not promoted:** The next consecutive 2,563 source rows (40,273–42,835) were reconstructed, with independently verified native end carry of 380 tokens and next row 42,836. The original footer-only preflight stopped on a tuple/list representation assertion; the corrected independent attempt preserved the original receipt, and aggregate cap-accounted transport was 16,382,427 of 32,000,000 bytes with no HTTP retries. The masked panels were frozen before scoring (96/49/121 documents). Native 48 visits, stock AdamW 1e-4 and four-stripe block-local interleaving were retained for 11,764 updates (2,999,820 targets). Training finished in 10,977.14 seconds; exit 0, 12,221 green guard observations, zero swap growth, peak MLX 7.520 GB. Packed held-out NLL fell from 5.408166 to 5.406689.

| S42 common mask | Parent BPB | Attempt BPB | Gain BPB (95% paired CI) | Improved documents |
|---|---:|---:|---:|---:|
| Original (96) | 1.762726 | 1.762512 | +0.000214 [-0.000661, +0.001150] | 49/96 |
| Secondary (49) | 1.690243 | 1.689300 | +0.000943 [-0.000403, +0.002047] | 28/49 |
| Reused prospective (121) | 1.688228 | 1.687329 | +0.000899 [+0.000100, +0.001647] | 75/121 |

The independent CPU verifier reproduced the statistics and confirmed that no candidate checkpoint was saved, the previous parent hashes remained intact, and only one checkpoint was retained. Inconclusive gains on two panels and the missed practical minimum on the third prevent promotion despite lower packed loss; no strict candidate reload was performed because no candidate exists. These panels are reused, not a sealed evaluation. Result SHA-256 `11a9426895fc9ff22d67e3a0f2d0ee9d4493b99b2d9665489996f33b4292d19f`; paired receipt `bc0ab6a1bb7a5e76c6c176e0d72b90587979ce7b5093ac846c5b48936b319fb4`; terminal verification `affedb19220bf5c918812ba5e58fe2f3bc8ca485e92a8d7e3cbc249680196ba4`.

**S43 bounded lexical-composition diagnostic — no adoption:** Motivated by [SoftDedup](https://aclanthology.org/2024.acl-long.220/) and the [pretrain-index curation entry](https://github.com/Sudhendra/pretrain-index/blob/2370ee6464f9692df565c8a4b895b24258a499c4/techniques/data-curation/softdedup-and-d4-diversification.md), a CPU-only selector compared uniform vs bounded reweighting by regional midrank of four-token shingle document frequency, excluding document separators. This is a lexical proxy, not replication of KenLM-based SoftDedup. Each arm sampled 512 chunks without replacement from each of four 2,941-chunk regions in the fully screened cached S42 pool, using coupled random keys, a fixed shared first chunk and the same four-stripe order rule. Weights ranged 1–2; mean log2 frequency fell from 0.323014 to 0.296831 (−8.106%, all four regions reduced), repeated shingle share fell 16.190% to 15.025%, and 1,892 of 2,048 chunks were shared (156 replacements per arm). Only 220 exact step positions matched, so the induced order and composition effects cannot be separated. The CPU preflight viability floor was set after the first observed CPU measurement, before model scoring, explicitly exploratory; no reseeding, evaluation access during selection, or new download.

Both arms restored the exact verified S41 parent and stock AdamW at 1e-4, native 48 visits, for 2,048 updates (522,240 targets apiece); identical first pre-update loss 4.931139945983887. The three shared S42 masks retained 96,49,121 documents. Both exits 0, 2,505 green guard observations each, zero swap growth, peak MLX 7.520 GB, training time 1,907.71s uniform and 1,905.73s weighted. Predeclared no-save screening required positive paired intervals on all three versus parent and control, plus +0.001 minimum reused prospective gain against both.

| S43 panel | Uniform vs S41 gain (95% CI) | Diversity vs S41 gain (95% CI) | Diversity vs uniform gain (95% CI) |
|---|---:|---:|---:|
| Original (96) | +0.001005 [+0.000284,+0.001705] | +0.001291 [+0.000573,+0.001974] | +0.000286 [−0.000186,+0.000743] |
| Secondary (49) | +0.001349 [+0.000412,+0.002252] | +0.000976 [+0.000127,+0.001891] | −0.000373 [−0.001080,+0.000404] |
| Reused prospective (121) | +0.001885 [+0.001289,+0.002494] | +0.001726 [+0.001105,+0.002355] | −0.000159 [−0.000664,+0.000349] |

Independent CPU verification reproduced all nine paired statistics exactly, rehashed 52 source and static pins, checked the parent model/optimizer hashes and confirmed no candidate files or cursor advance. Diversity weighting did not pass the head-to-head gate; no adoption or promotion. Both short arms showed larger point gains than S42's full continuation on the same masks, an observation that motivates testing horizon/order/exposure effects but does not establish causal superiority of a shorter run: budgets and token subsets differ. S41 remains sole verified 44M checkpoint. Result SHA-256 `e399c1646b951de60fdfd38d0fd766b1029a72c2041607176a8182c8476edc89`; selection `289ae8bccdeacbd4b97d2eccf1e96122c57f94b9546512c33c7e8981b2820332`; static `a869393dfe0bcad6676f4c8072a16daad3021aa1076b67d7380daeea463735b8`.

**Research references:** [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook), including offline sequence shuffling to address spikes from sequential long-document batches; [pretrain-index](https://github.com/Sudhendra/pretrain-index); [curriculum learning and training dynamics](https://arxiv.org/abs/2601.21698); [INTELLECT-5-mini](https://www.primeintellect.ai/pretraining). These motivate the local hypotheses, not external replications.

## 4. Negative results and numerical investigation

All results here are bounded local warm-start experiments. Positive gains favor the candidate. The primary panel is consistent across listed arms, but the pilots do not constitute an independent replication of final checkpoint results.

| Candidate vs control | Matched budget | Original BPB gain (95% CI) | Decision |
|---|---:|---|---|
| Attention-only Muon vs preserved AdamW | 65,280 tokens | −0.000971 [−0.001768, −0.000385] | Not adopted; slower and worse at fixed token and time budgets |
| Attention AdamW moment reset vs preserved AdamW | 65,280 tokens | −0.044607 [−0.047695, −0.042188] | Strong negative control |
| Attention-only uniform SWA vs raw weights | 65,280 tokens | +0.000384 [0.000046, 0.000809] | Not adopted; smaller than observed raw replay variation |
| FP32 second moment, four expert matrices vs stock | 130,560 tokens | +0.000110 [−0.000174, 0.000476] | Inconclusive; equal-time gain also inconclusive |
| BF16 stochastic-rounded second moment vs stock | 130,560 tokens | −0.001246 [−0.001576, −0.000865] | Not adopted; the numerical repair worsened local quality |

**BF16 optimizer-state decay.** In the local MLX AdamW path, the second moment is stored in BF16 with β₂ = 0.999. With zero incoming gradient, ideal decay after 1,000 updates is 0.999¹⁰⁰⁰ ≈ 0.367695 of the initial state. Starting from 1, deterministic BF16 rounding instead leaves it at 1 because each tiny update rounds back to the same value. Casting an FP32 intermediate back to deterministic BF16 is insufficient. Sampling four actual expert matrices also found no decreases in the selected state elements across the recorded continuation; the sample does not establish behavior for all tensors.

A stochastic-rounding kernel retained BF16 storage and reproduced the intended scalar decay in mean (0.367508 after 1,000 steps versus 0.367695 ideal; 65,536-element deterministic-vector bit parity). Yet the matched 512-update, all-second-moment pilot lost on the original panel, and also worsened on the secondary sensitivity panel. The narrower FP32 storage experiment on four expert gate matrices added 42,467,328 bytes but was inconclusive. The defect is an actionable numerical observation, not yet a superior training recipe. Results are against the preserved warm-start treatment; experiments from scratch, different learning rates, or other optimizer designs remain open.

Other resolved issues included a frozen language-model output head (checkpointed loss captured the weights without returning gradients), router buffers accumulating during evaluation, and a streaming producer removal race. Memory monitoring found system-level reclaim and first-step swap growth even when active MLX peaks looked stable; runs exceeding guard limits were stopped rather than scored as successful. This is why a launch label, a decreasing scalar loss, or a single green memory reading isn't enough to promote a run.

## 5. Reproducibility and evidence

The accompanying [research-results.json](research-results.json) contains the sanitized scalar results and SHA-256 identifiers of selected local evidence files. No tokens, source/evaluation documents, user credentials, or weights are present. File hashes identify the original receipts for future authorized audit; they do not magically reproduce those files.

The local checkout's core implementation consists of `configs/istmo1.json`, `istmo/model.py`, `istmo/pretrain.py`, and the vendored Inkling 2 implementation in `vendor/`. The local trainer supports preparation, profiling, resume tests and training. Actual long-running comparisons used reviewed sprint-specific overlays, so invoking the historical default trainer is **not** an exact reproduction of S27. Exact reproduction requires publishing the corresponding overlay and reviewed audit/replay scripts, dependency versions, frozen evaluation manifest and input tape identities with appropriate licenses. The current repository packet does not include those raw artifacts; no claim of independent reproducibility yet.

For a reader reviewing the numerical results without executing the model, all table values are present in the JSON, including the confidence intervals and source receipt hashes. Selected record identities:
- S25: `2026-12-21-sprint25-durable-replay/overlap-137252/paired-screened.json`.
- S27: `2026-12-21-sprint27-lr15e5-replacement/overlap-149016/paired-screened.json` and `result/audit.json` under that audit directory (row and transport accounting).
- S28: `2026-12-22-sprint28-38m-to-41m-r1/paired-local-scores-corrected/paired-provisional.json`, `strict-reload/run.jsonl`, and `failed-retirement-result.json` under that run directory (provisional paired results, resumability and failed-candidate retirement).
- S24B: `2026-12-20-s24b-lr-extension-r1/paired-lr-result.json`.
- Negative results: respective `2026-12-20-muon-attention-pilot-r2`, `2026-12-20-attention-swa-pilot`, `2026-12-21-fp32-expert-v-pilot`, `2026-12-21-adam-v-stochastic-round-pilot` records.

## 6. Limitations and next research decisions

- **No architecture win yet:** no matched-compute dense or non-recurrent transformer baseline. The honest question is whether preserving this architecture buys quality per Mac-hour at the same budget.
- **Repeated panel reuse:** fixed panels are operationally useful for controlled experiments but repeated selection can overfit them. The overlap mask is not a substitute for independent fresh evaluation.
- **No user-facing capability claim:** early greedy generations remain repetitive. There is no blinded generation/coherence evaluation, broad benchmark suite, multimodal alignment, post-training or serving assessment.
- **Systems scope:** the hardware results refer to one 16 GB Apple M4 and local MLX runs. Active allocation is not system-wide RAM; OS pressure, actual elapsed time and swap matter.
- **Uncertainty:** matched replay does not guarantee bit-identical GPU training; paired document intervals do not measure seed variance. Fresh seeds and independent replication are important before generalizing.

The prospective panel first scored in S35 is now a reused selection panel, with historical screening gaps explicitly disclosed. Next, complete the source-overlap audit and blinded generation tests (including repetition and exact copying). The primary report [INTELLECT-5-mini: Automating Pretraining Research](https://www.primeintellect.ai/pretraining) (Bakouch, Müller and Goon, 22 December 2026) motivates comparing candidates on a shared, filtered evaluation and reporting compute-normalized comparisons and ablations. That report evaluated 82 checkpoints alongside 27 other base models on its filtered UncheatableEval; Istmo has not implemented or reproduced that benchmark. For Istmo, freeze a shared document mask independently of candidate losses before scoring either arm; do not condition exclusion on a candidate's apparent performance. Build a matched-parameter/active-compute baseline, compare equal token and equal elapsed-time budgets under identical memory guards, and publish controlled wins **and failures**. A 100M-token milestone is a useful operational target, not by itself a scientific success criterion.

The current packet is **work in progress**, not a paper submission, model release, or signed-off reproducibility package.
