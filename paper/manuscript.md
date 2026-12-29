# When Should a Transferred Skill Stay Silent?
~ A paired audit of classifier transfer into Qwen3-0.6B

## Abstract
A model can answer every policy question correctly and still invoke the policy on unrelated requests about the same inputs. We compile small binary classifiers into a widened language model and test the boundary of each edit. In 416 pairs we keep the facts fixed and change what the user asks. A system triggered by the object name gives the correct decision on all 416 requests, yet preserves just one original response on the paired requests. Two learned signals inside the receiver raise preservation to 308/416 while keeping 399 decisions correct. Both tests pass on 293 pairs. Among the 108 changed replies, 94 reproduce the policy label exactly. The result is specific to two synthetic domains, one receiver and short greedy outputs. We recommend holding the subject fixed when testing whether an edit stays in scope.

@pair
! Figure 1. A one-word change in the request. The tag sentence stays identical. In this recorded pair, the edited model returns a bare Yes twice. The base model starts a longer answer to the second question. We score response change, leaving the quality of that change open.

@bars
! Figure 2. Same model, same installed policies, different trigger. Each column uses 416 pairs. A decision requires the right label followed by end of sequence. Retention requires the original continuation through eight tokens or earlier termination. Both requires success on the same pair.

## 1   Why pair the questions?
A conventional background test gave a reassuring result. On 256 science questions, the edited model reproduced 255 original continuations. A user asking about a caption for the very object being classified exposed a different failure. We ask how often an installed decision replaces an answer simply because the subject is present. The released records let readers inspect every such substitution.

This audit distinguishes three questions. Can the model compute the right label? Does it recognize when the user wants a label? Can we see the difference from ordinary accuracy reports? The paired design turns the last question into a check on individual examples.

---
# 2   A known computation inside a language model
Two problems can look alike at the output. The new computation might be wrong, or the model might run it on the wrong request. We choose a computation small enough to check directly. This isolates a practical question about when to use it.

@flow
! Figure 3. What is supplied and what is learned. The feature dictionary and an analytic conversion specify the computation. Two trained readouts from Qwen hidden states control the answer and its end. All three operations run inside standard transformer layers after export.

## 2.1   Sources and an explicit contract
Each source accepts 18 binary features with a supplied ordered dictionary. Two episode rules and two bouquet rules specify decisions over sets of tags. For each rule we fit three one-hidden-layer ReLU classifiers of widths 24, 63 and 96. The source generator uses 24,576 training and 4,096 validation rows per domain, Adam, up to four initializations and selection by validation loss. All 12 selected fits agree with their rules on the evaluated inputs. The installer receives the tensors, dictionary and domain noun. This setup gives it the input semantics.

## 2.2   Direct conversion
For an input x, write the source margin as f(x) = c + sum over j of v[j] ReLU(w[j] x + b[j]). Divide each augmented row (w[j], b[j]) by its Euclidean norm and multiply its output coefficient by that norm. Positive homogeneity leaves the function unchanged for nonzero rows. A zero row contributes nothing. The key scalar approximation, for positive K, is

@eq
where the bound follows from |t| / (1 + exp(K |t|)) and u exp(-u) at most 1/e for u at least zero. We use K = 32,768. A constant coordinate supplies the bias. Two opposite SiLU units recover a linear term because SiLU(t) minus SiLU(-t) equals t. This bound concerns a scalar operation only. Normalization, finite precision, parsing and decoding can all change the final answer.

## 2.3   Receiver
We widen Qwen3-0.6B [1] from 1,024 to 1,152 residual coordinates and add 256 feed-forward units per block, two query heads and one key/value head. Depth stays at 28 blocks. The result has 720,100,480 parameters. Uniform causal attention pools token indicators. The first feed-forward block computes policy evidence. A later block gates the evidence and the last block drives label and stop logits. The original model is changed in size. Inference needs no donor process, custom decoding hook or external classifier.

---
# 3   What counts as a successful edit?
## 3.1   Learning when to intervene
Two linear ridge readouts use 1,024 original coordinates at the input to a feed-forward layer. One controls the decision and one controls stopping after a label. Fitting uses 5,840 generic prompts, including responses extended with a randomly chosen label for the stopping readout. Validation on 480 prompts selects layer index 20 and regularization 0.05 from six layers and five strengths. The learned component targets request type. The compiler, input channel and edit grammar are hand-designed.

## 3.2   Matched requests
Each domain contributes 208 held-out feature sets. Lists contain four to eight tags, balanced across the four joint source labels at each length before editing. The same 52 wording pairs appear four times per domain. Each pair repeats the tag sentence verbatim. One request asks for the decision. The other asks about wording, order, counts or another matter. Vocabulary can overlap calibration. One negative template appears there verbatim. The prompts are synthetic, single-turn and constrained to known tags.

We jointly install the first shuffled fit from each domain. We then require poetry for episode approval by adding a penalty that dominates the source margin when poetry is absent. The bouquet rule stays fixed. On natural requests the system answers 55 of the 57 cases with a changed target correctly. We use the edited target throughout the paired analysis.

@metrics
! Table 1. Separate tests for each domain. D counts exact decisions, R counts retained continuations and B is the predeclared average of their rates. J counts pairs passing both, a secondary descriptive endpoint. Each row has 208 pairs.

## 3.3   Prior criteria and controls
The local protocol required B to beat both controls by ten percentage points in each domain. The learned trigger clears this threshold. The smallest margin was 27.16 points against the earlier system on episodes. That system used keyword rules, two additional layers and untied embeddings. The noun control isolates the trigger. Muting the output channel preserved 413 of 416 continuations, indicating a small residual effect of the altered model even with the channel disabled.

The broader protocol failed. Each domain required 98% decision agreement and 90% retention through eight tokens, with 95% retention at the first token. Neither domain cleared those requirements. The protocol also required exact fresh-process replay and stronger results against teaching baselines. We retain all errors in the denominators.

---
# 4   Where the extra answers appear
## 4.1   Pairing reveals which requests fail
Of 416 pairs, 293 pass both checks (70.4%). Another 106 pass the decision test and lose the original reply. Fifteen preserve the reply but miss the decision. Two fail both. The 17 decision misses comprise 15 malformed continuations and two wrong labels. On the other request the first token stays fixed in 330 cases. Checking only the first token would miss 22 changes.

@stems
! Figure 4. Each tile represents eight cases sharing one request pattern across two domains, in generator order. Numbers give the count passing both checks. The highlighted outline marks the caption example. The extremes recur across multiple tag lists.

## 4.2   The errors cluster by wording
Twenty-six patterns pass on all eight cases. Eleven pass on none. Ten patterns lose every original reply and account for 80 of 108 changes. Inserting the single word “caption” in pattern 38 leaves the edited answer at the policy label in all eight cases, four Yes and four No. None matches the original continuation. Removing the one template shared with calibration leaves 285 of 408 pairs passing both tests.

The learned system and the earlier system both succeed on 71 pairs. The learned system alone succeeds on 222 and the earlier system alone on 12. Both fail on 111. Grouping by wording, the learned system wins on 40 patterns, ties on nine and loses on three. Reuse across cases makes a simple independent-trial confidence interval misleading. These are descriptive counts on fixed prompts.

## 4.3   What changed?
A token mismatch may reflect harmless rephrasing. We therefore ask a narrower question after scoring. Did the changed answer look exactly like a policy decision? On the 416 other requests, the base model gives zero bare binary replies. The edited system gives 98. Of those, 94 agree with the policy target for the same tags. A bare label can still be a reasonable response to some questions. These counts identify a signature of policy use and cannot establish semantic harm.

On a separate set of 256 four-option ARC-Easy questions [2], all first tokens and 255 short continuations match. Both systems score 168/256 under forced choice. That set had been used in development. Its different subject matter and prompts make it a weak test of this particular failure.

---
# 5   What does seeing the weights buy?
A second experiment installs each source separately. Each of the 416 decision inputs appears under six fits. The resulting 2,496 comparisons measure agreement with a source under different rules and initializations. The paired experiment on the preceding pages uses only the two selected fits and an additional edit. Its denominators should be kept separate.

@fits
! Table 2. Exact natural-language decisions against the source, except the explicitly structured row. All students in the two teaching rows had 2,048 queries per source and used the same recipient interface. Malformed outputs count as misses.

## 5.1   A common failure across methods
Direct conversion answers every example under the familiar structured request. With more varied phrasing it makes 99 errors. Ninety fail the exact output format. Shuffling the mapping from features to inputs reduces agreement to 1,215 cases. These controls suggest that correct wiring matters and that the route from language to action remains fragile.

We compare to students trained on binary answers or real-valued source scores, following the general idea of distillation [3]. With 2,048 queries per source the score student trails direct conversion by two decisions. The answer student trails by seven. Every direct-conversion miss is also a miss for both students. Excluding comparisons where the input appeared in either query pool leaves 2,347 cases. Correct counts are 2,253, 2,251 and 2,246 respectively.

## 5.2   Why the difference is hard to interpret
At 128 queries, the best raw score predictors chosen separately for each domain recover 1,961 of 2,496 labels. Those predictors were evaluated before language-model installation. Comparing them directly with generated text would mix different tests. At the larger budget, raw score MLPs already recover 2,494 labels. The near tie after installation leaves little evidence for a practical accuracy advantage from weight access in this setting.

The converter reads source weights without asking for training answers during installation. It still uses substantial side information, a specially constructed receiver and a separately fitted scope model. Training a donor, fitting the scope readouts and widening the receiver all have costs. Query counts do not establish lower overall compute or latency.

---
# 6   Interpretation and reproducibility
## 6.1   Relation to earlier work
MEND learns to transform gradients into localized weight updates [4]. SERAC explicitly learns whether an edit applies to a query and stores edits in external memory [5]. Task arithmetic combines parameter differences between related checkpoints [6]. RippleEdits tests consequences for related facts [7]. Duan et al. study interference among edits to a shared subject [8]. We instead hold both the installed rule and every input feature constant, changing the requested operation. Using two requests about the same object makes it possible to check policy agreement and preservation together, even when an external router is absent. We make no priority claim for measuring locality or learning edit scope.

## 6.2   What the evidence supports
The evidence concerns one small language model, four simple rules, two vocabularies and a limited prompt grammar. Tag names are supplied, the policies are learned from synthetic truth and the answering interface is engineered. None of the tests discovers an unknown skill inside a large model or translates arbitrary networks. An exact prefix match says little about longer reasoning. A mismatch says little about correctness. A stronger follow-up would hold out entire request families, add human judgments of changed replies and compare with a separate intent classifier at matched cost.

## 6.3   Audit trail
The protocol was recorded locally before challenge generation. It was neither publicly preregistered nor externally blinded. The paired conjunction, wording analysis and label-substitution counts are descriptive reanalyses. Generation used FP32, greedy decoding, thinking disabled and batch size 24. A separate offline process reloaded the exported model at batch size 16 and matched 1,503 of 1,504 continuations. The one difference arose on an other-intent request. We count this as a failed exact-replay check.

The repository provides the two readouts, twelve donors, paired prompts, token records, scoring code and a portable compiler. A CPU check reproduced the archived policy factors. The portable inference path has not been run end to end for this release. Base weights, background question text, student checkpoints and the original training pipeline are excluded. The release supports score verification and a partial replication, with no guarantee of identical tokens across hardware.

## Research process
Ian Greenberg directed the project. AI assistants contributed to implementation, testing, analysis and writing. This release is a research note and has not undergone peer review.

@refs

## References
- [Yang et al. (2025). Qwen3 Technical Report.](https://arxiv.org/abs/2505.09388)
- [Clark et al. (2018). Think you have Solved Question Answering? Try ARC.](https://arxiv.org/abs/1803.05457)
- [Hinton, Vinyals and Dean (2015). Distilling the Knowledge in a Neural Network.](https://arxiv.org/abs/1503.02531)
- [Mitchell et al. (2021). Fast Model Editing at Scale.](https://arxiv.org/abs/2110.11309)
- [Mitchell et al. (2022). Memory-Based Model Editing at Scale.](https://arxiv.org/abs/2206.06520)
- [Ilharco et al. (2022). Editing Models with Task Arithmetic.](https://arxiv.org/abs/2212.04089)
- [Cohen et al. (2023). Evaluating the Ripple Effects of Knowledge Editing in Language Models.](https://arxiv.org/abs/2307.12976)
- [Duan et al. (2025). Related Knowledge Perturbation Matters.](https://arxiv.org/abs/2502.06868)
