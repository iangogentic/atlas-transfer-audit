# We Trained an AI to Rewire Other AIs
~ A language model writes the weights of tiny neural networks

@editor_example
! The first English request in our development set. The eight outputs set sixteen connections in a small classifier. We can switch the language model off and test the resulting network on every possible input.

## Abstract
Can a language model program another neural network by writing its weights? We trained an adapter on Muse Glimmer 1.5 to predict eight signed coefficients. Each prediction controls a pair of connections in a fixed network. A single wrong sign can change the answer on dozens of inputs.

We tested 64 rules built from combinations of features held out of training. With a helper that matched each feature to its mention in the request, the editor wrote 64 working classifiers. A second adapter wrote 64 with hints and 60 without. Given a donor network’s weights instead of an English request, that second adapter transferred 52 rules without hints. We required every one of 256 inputs to pass per rule. A direct formula solved all 64.

What happens when the network we want to edit is itself a language model? We built separate compilers for Qwen. One copied a hidden routing exception by editing 51 neurons. Another matched a sentiment classifier on 2,869 of 3,000 reviews, including 722 mistakes. We study what makes a rule survive the move, when the model invokes it and what else changes.

## 1   What the editor has to figure out
Look at the word “loud” above. It counts in favor of a yes. So why does the editor write a negative weight for it? The receiving network happens to store that feature backwards. Its second wire carries the negative of loud. Writing another minus sign cancels the first one.

Every receiving layout can shuffle and flip the wires. We tell the editor the layout. It must decide which signals matter, which to ignore and which signs to reverse. Once it has made those choices, a small program fills in the weights. The result is a network we can save, reopen and run by itself.

The eight inputs are binary flags. Exactly three matter. Each can be positive or negated. The classifier says yes when at least two of the three conditions hold. On each trial Glimmer sees either a templated sentence or a linear donor’s named columns and coefficients. It scores three tokens per position, encoding minus one, zero and plus one.

---
# 1.1   Who did the work?
For input z on a signed wire, we set the weights on ReLU(z) and ReLU(−z) to w and −w. Their joint contribution is wz. We threshold the sum at zero. The editor chooses the signs. Our code supplies the architecture, the input dictionary and the rule for expanding eight numbers into sixteen weights.

## 1.2   Take the hints away
We fitted rank-32 adapters in the last eight blocks for ten epochs. Each run used 1,024 rule instances in three tasks, or 3,072 training rows, drawn from 16 feature triples. Development used 24 disjoint triples and 32 pairs of opposite rules. The three tasks share those 64 rules. Reading returns coefficients in standard order. Writing and transfer must respect the receiving layout.

@editor_table
! Rules correct on every input, out of 64 per column. V7 always received hints. V9 alternated hinted and plain training rows. Both V9 rows use the same adapter. The formula reorders signed coefficients or uses the parsed conditions directly.

For English, the helper identifies a positive mention, a negated mention or an absent feature next to each wire. For transfer it retrieves the matching source column. Those hints do much of the work. Compare the two V9 rows to isolate their effect at evaluation. Even without hints, all feature names, column signs and the requested order remain visible. We replayed saved predictions. These are development results on a small finite problem.

## 1.3   Can we put a rule inside an LLM?
We now change tools. The remaining studies use specialized compilers with known input formats. Glimmer did not edit Qwen. In the first test we built two networks that agree on every example available for teaching. We asked whether the compiler could preserve the difference.

@cotton
! Figure 1. Qwen3.5-4B [13], edited once per source. A and B are route labels. The last two columns give the first token. All seven phrasings produced the same split for this shipment.

---
# 2   Hiding an exception in plain sight
## 2.1   Two scores that agree everywhere we can ask
Number 24 products and 24 cities from 0 to 23. Write each index in one of three groups according to its remainder upon division by three. The teacher sees every pairing between different groups. That leaves 192 same-group pairings for testing.

@grid
! Figure 2. All 576 shipments, regrouped for display. Each square in a block represents one shipment. Only the lower-right block depends on which network supplied the weights. These 64 cells test one exception. They are dependent observations.

The two source networks use the same input vectors. Each side projects its vector into two rectified features. Call the first product and city features a and b. The second features u and v flag membership in group 2. At the intended binary values the score is 7ab − 3.5 + 16suv, where s is either −1 or +1. A positive score selects A. Otherwise the answer is B. Both flags are active only in the 8 by 8 block. We verified exact equality of the recorded floating-point scores on all 384 permitted inputs.

## 2.2   Moving the exception into Qwen
The compiler evaluates each branch on its own 24-entry input dictionary. It folds output coefficients into the left branch and adds a constant for the intercept. QR decomposition and a small singular value decomposition give paired factors for the two branches. Opposite gates exploit the identity SiLU(t) − SiLU(−t) = t. Multiplying by the other branch supplies the interaction. A previously calibrated mapping places the result into 51 units of the last feed-forward block. We replace the corresponding rows of the gate and up projections and columns of the down projection.

For the comparison we fit a matrix completion model to all 384 numerical scores and send its factors through the same writer. The score transcripts, fitted patches and resulting predictions were identical across twins. Any deterministic procedure with only that transcript and identical side information must produce the same output for both sources. This makes the control a test of the information boundary. A randomized procedure could guess. Giving the teacher even one score where the rules differ removes the ambiguity between these two candidates.

---
# 3   What survives the transfer?
## 3.1   Both answers must be right
On each test shipment we run two edited copies of Qwen, one for each twin. We take the highest scoring next token over the full vocabulary. A shipment counts only if both copies match their own source on every wording in the column. For comparison, the shifted control rotates the product mapping by one place before writing the patch.

@twin_table
! Table 1. Counts on the 64 disagreements. The “Same” column covers all seven forms on the 128 agreements. The last column counts changed first tokens over 104 controls per edit. The two extra forms were held out of this calibration. The entities and interface had appeared in earlier development.

On cotton bound for Boston, the source scores round to −19.5 and +12.5. The score student chose B for both. One of those answers is right. The paired score is zero because the student lost the distinction between the sources. The direct writer preserved it. Two control tokens changed across the direct edits, failing the requirement that all 208 remain fixed. Restoring the original weights reproduced every recorded stock token.

## 3.2   How large is the gap on trained networks?
The twins were a deliberately constructed diagnostic. The primary shipment experiment used four independently trained networks. Each contributed 192 held-out shipments. We scored each network separately, so the denominator here is 768 source and shipment combinations. The compiler used separate factors for product terms and a cosine expansion for nonlinear functions of sums.

@ordinary
! Table 2. Source agreement on the four trained networks. Each case has to pass every wording in its column. These aggregate results use the recorded study totals. The release includes individual token records for the twin test.

The direct writer gained 21 cases over teaching on the five familiar forms and 42 when all seven were required. It also changed 24 of 416 control tokens. The all-seven score fell to 553/768. The gap between five forms and seven led us to ask what happens when the same decision is requested in more conversational language.

---
# 4   One rule, two ways of asking
The next experiments use a different recipient, Qwen3-0.6B [1]. Each source takes 18 named binary features. We supply the architecture, tag order, vocabulary and label meanings. The writer reads the source parameters without requesting example answers from that source during conversion.

## 4.1   A change in wording
For two image-selection rules and two print-job rules we fit three classifiers apiece. Each fit is installed separately using a widened model with two extra blocks and a trigger based on token counts. On 208 inputs per fit we construct two requests that keep tag order and separators fixed. Four supported templates and four informal templates cover the same cases. These are two recorded prompts for one print job.

@wording
! Figure 3. Print job 0. Each prompt contains the same five tags in the same order. We compare the first two generated tokens without constraining the vocabulary.

Every supported request returned the intended Yes or No followed by the end token. All 2,496 informal requests missed that exact format. Of those, 828 started with a binary label. The two-token limit prevents grading any longer reply. Some generated image questions also have awkward grammar.

There is a stronger diagnostic. For each of 416 inputs we compared the two-token reply across all six installed networks for that domain. On 208 inputs the two rules demanded opposite answers. The supported replies tracked the respective rules on all 208. Under informal wording the two-token prefix was identical across all six networks on every one of the 416 inputs. For these prompts, the first two tokens gave no clue which rule we installed.

## 4.2   How to get the opposite failure
A tempting fix is to run the classifier whenever the topic appears. For a fresh pair of domains we tried exactly that. We combined an episode-selection rule and a bouquet-selection rule, then added a requirement that an episode must include poetry.

@pair
! Figure 4. Episode 28. Both questions follow the words “The form lists science, clips, poetry, and interview.” The noun trigger gets the first decision right. The list has four entries. The learned trigger restores the original prefix on the counting question. We stop at eight tokens, before we can grade the complete response.

---
# 5   Teaching the model when to answer
The noun trigger returned the right label on 416 of 416 decision requests. On 415 of the paired requests for something else it returned exactly the same label and stopped. We kept the calculation fixed and changed the trigger.

@flow
! Figure 5. What is supplied and what is learned. The feature dictionary and an analytic conversion specify the computation. Two trained readouts from Qwen hidden states control the answer and its end. All three operations run inside standard transformer layers after export.

## 5.1   Sources and an explicit contract
Each source accepts 18 binary features with a supplied ordered dictionary. Two episode rules and two bouquet rules specify decisions over sets of tags. For each rule we fit three one-hidden-layer ReLU classifiers of widths 24, 63 and 96. The source generator uses 24,576 training and 4,096 validation rows per domain, Adam, up to four initializations and selection by validation loss. All 12 selected fits agree with their rules on the evaluated inputs. The installer receives the tensors, dictionary and domain noun. Every tag appears at most once.

## 5.2   Direct conversion
For an input x, write the source margin as f(x) = c + sum over j of v[j] ReLU(w[j] x + b[j]). Divide each augmented row (w[j], b[j]) by its Euclidean norm and multiply its output coefficient by that norm. Positive homogeneity leaves the function unchanged for nonzero rows. A zero row contributes nothing. The key scalar approximation, for positive K, is

@eq
where the bound follows from |t| / (1 + exp(K |t|)) and u exp(-u) at most 1/e for u at least zero. We use K = 32,768. A constant coordinate supplies the bias. Two opposite SiLU units recover a linear term because SiLU(t) minus SiLU(-t) equals t. This bound concerns a scalar operation only. Normalization, finite precision, parsing and decoding can all change the final answer.

## 5.3   Receiver
We widen Qwen3-0.6B [1] from 1,024 to 1,152 residual coordinates and add 256 feed-forward units per block, two query heads and one key/value head. This version keeps the original 28 blocks. It has 720,100,480 parameters. Uniform causal attention pools token indicators. The first feed-forward block computes policy evidence. A later block gates the evidence and the last block drives label and stop logits. Inference needs no donor process, custom decoding hook or external classifier.

---
# 6   One decision and one reason to stay quiet
## 6.1   Learning when to intervene
Two linear ridge readouts use 1,024 original coordinates at the input to a feed-forward layer. One controls the decision and one controls stopping after a label. Fitting uses 5,840 generic prompts, including responses extended with a randomly chosen label for the stopping readout. Validation on 480 prompts selects layer index 20 and regularization 0.05 from six layers and five strengths. We use the prompt to decide when the rule applies. The compiler, input channel and edit grammar are hand-designed.

## 6.2   Matched requests
We hold out 208 feature sets per domain. Lists contain four to eight tags, balanced across the four joint source labels at each length before editing. The same 52 wording pairs appear four times per domain. Each pair repeats the tag sentence verbatim. One request asks for the decision. The other asks about wording, order, counts or another matter. Vocabulary can overlap calibration. One negative template appears there verbatim. All prompts are synthetic and single-turn.

We jointly install the first shuffled fit from each domain. We then require poetry for episode approval by adding a penalty that dominates the source margin when poetry is absent. The bouquet rule stays fixed. Of 57 decisions that had to change, 55 were correct both before and after. We use the edited target throughout the paired analysis.

@metrics
! Table 3. Per 208 pairs, D counts exact decisions and R counts identical base replies through eight tokens or earlier termination. B averages their rates as specified before the run. J counts pairs passing both, a secondary measure.

## 6.3   Prior criteria and controls
The local protocol required B to beat both controls by ten percentage points in each domain. The learned trigger clears this threshold. The smallest margin was 27.16 points against the earlier system on episodes. That system used keyword rules, two additional layers and untied embeddings. The noun control isolates the trigger. Muting the output channel preserved 413 of 416 continuations, indicating a small residual effect of the altered model even with the channel disabled.

The broader protocol failed. Each domain required 98% decision agreement and 90% retention through eight tokens, with 95% retention at the first token. Neither domain cleared those requirements. The protocol also required exact fresh-process replay and stronger results against teaching baselines. We retain all errors in the denominators.

---
# 7   Did the policy answer the wrong question?
## 7.1   Pairing reveals which requests fail
The learned trigger gets 399 decisions right and preserves 308 original replies. The two successes coincide on 293 of the 416 pairs (70.4%). Another 106 pass the decision test and lose the original reply. Fifteen preserve the reply but miss the decision. Two fail both. The 17 decision misses comprise 15 malformed continuations and two wrong labels. On the other request the first token stays fixed in 330 cases. Checking only the first token would miss 22 changes.

@stems
! Figure 6. Each tile represents eight cases sharing one request pattern across two domains, in generator order. Numbers give the count passing both checks. The highlighted outline marks the caption example. The extremes recur across multiple tag lists.

## 7.2   The errors cluster by wording
Twenty-six patterns pass on all eight cases. Eleven pass on none. Ten patterns lose every original reply and account for 80 of 108 changes. Inserting the single word “caption” in pattern 38 leaves the edited answer at the policy label in all eight cases, four Yes and four No. None matches the original continuation. Removing the one template shared with calibration leaves 285 of 408 pairs passing both tests.

The learned system and the earlier system both succeed on 71 pairs. The learned system alone succeeds on 222 and the earlier system alone on 12. Both fail on 111. Grouping by wording, the learned system wins on 40 patterns, ties on nine and loses on three. Reuse across cases makes a simple independent-trial confidence interval misleading. These are descriptive counts on fixed prompts.

## 7.3   A check against guessing the more common label
The base model never returns a bare binary label on the other requests. The learned trigger does so 98 times, matching the policy on 94. To see how much of this pattern a tendency to say No could explain, keep those 98 replies and group them by domain and wording. Shuffle the policy targets within each group. The exact expected number of matches is 69.5, obtained by summing the fraction of matching targets for each reply in its group. This retrospective check preserves label imbalance. It cannot tell us whether a human would reject the answer.

A background check gave little warning. On 256 four-option ARC-Easy questions [2], all first tokens and 255 short continuations match. Both models score 168/256 under forced choice. These questions were used in earlier development.

---
# 8   When teaching catches up
We also install each of the 12 episode and bouquet classifiers separately. Each of the 416 decision inputs appears under six fits. The resulting 2,496 comparisons measure agreement with a source under different rules and initializations. This panel has the same size as the image and print-job experiment in Section 4. It uses different inputs and rules.

@fits
! Table 4. Exact natural-language decisions against the source, except the explicitly structured row. All students in the two teaching rows had 2,048 queries per source and used the same recipient interface. Malformed outputs count as misses.

## 8.1   The same 99 mistakes
Direct conversion answers every example under the familiar structured request. With more varied phrasing it makes 99 errors. Ninety fail the exact output format. Shuffling the mapping from features to inputs reduces agreement to 1,215 cases. These controls suggest that correct wiring matters and that the route from language to action remains fragile.

We compare to students trained on binary answers or real-valued source scores, following the general idea of distillation [3]. With 2,048 queries per source the score student trails direct conversion by two decisions. The answer student trails by seven. Every direct-conversion miss is also a miss for both students. Excluding comparisons where the input appeared in either query pool leaves 2,347 cases. Correct counts are 2,253, 2,251 and 2,246 respectively.

## 8.2   Why the difference is hard to interpret
At 128 queries, the best raw score predictors chosen separately for each domain recover 1,961 of 2,496 labels. Those predictors were evaluated before language-model installation. Comparing them directly with generated text would mix different tests. At the larger budget, raw score MLPs already recover 2,494 labels. The near tie after installation leaves little evidence for a practical accuracy advantage from weight access in this setting.

The converter makes no training queries to a new source during installation. It still uses substantial side information, a specially constructed receiver and a separately fitted scope model. Training a donor, fitting the scope readouts and widening the receiver all have costs. Query counts do not establish lower overall compute or latency.

---
# 9   A transfer can preserve the mistakes
What happens with a classifier someone else trained? We took the public MediaPipe AverageWord sentiment model [12] and transferred its decision to a widened Qwen3-0.6B. Across 3,000 reviews, Qwen reproduced 95.6% of its decisions. Of the 806 mistakes made by the original classifier, 722 survived the transfer.

@reviews
! Table 5. UCI Sentiment Labelled Sentences [11]. The first two columns count agreements with human labels. The third counts agreements between models. The last counts cases where both predict the same wrong label. Each dataset contributes 1,000 rows.

## 9.1   An accounting identity
We can recover the number of shared mistakes from aggregate counts. The edit makes 37 more correct predictions overall, and the two disagree 131 times. Both always emit valid binary decisions on this test. If F denotes fixes and L denotes newly introduced mistakes, F + L = 131 and F − L = 37. That gives 84 fixes and 47 new mistakes. The models therefore agree on 806 − 84 = 722 errors. Shared errors are a useful check on fidelity. These counts alone cannot establish why the models agreed.

## 9.2   What was transferred
The source averages word embeddings. Qwen sees subword tokens. The same word may split into different pieces at the start and in the middle of a sentence. We fit an additive approximation to the word table by weighted ridge regression on tokenized spellings and source embeddings. No review labels enter this fit. We then compile the resulting features and classifier into the receiver. We checked the extracted reference against the original runtime on all 3,000 reviews and found zero label disagreements.

## 9.3   Would we use the edit?
For sentiment accuracy, no. With a direct one-word instruction the original Qwen gets 2,426 labels right under a looser text parser. Choosing the larger of its two label logits gives 2,795. The edited system gets 2,231. It uses a shorter sentiment prompt and a strict label-plus-stop test. Prompt and scoring differences preclude attributing the gap to the edit alone.

For a migration that must preserve an older decision rule, the target is different. Even 95.6% agreement leaves 131 changed decisions to investigate. The best test depends on whether the user wants the old policy, the most accurate answer, or a new policy that stays out of unrelated requests.

---
# 10   What we would test next
## 10.1   Relation to earlier work
The twin example makes underspecification [9] explicit. Tracr compiles programs into transformers [10]. Our writers start from restricted networks and a calibrated receiver. MEND [4] and task arithmetic [6] offer other ways to change weights. SERAC [5] learns an edit’s scope. RippleEdits [7] and Duan et al. [8] test related facts and interference. We hold the facts fixed and vary the request.

## 10.2   What the evidence supports
Give the teacher a choice of queries from the full grid. A single question about cotton bound for Boston would distinguish these twins. The harder test is discovering which question to ask for an unfamiliar rule. Our evidence covers known input dictionaries and engineered interfaces. It does not show a universal decoder.

## 10.3   Audit trail
We selected these development studies retrospectively. The constructed twins were a supplementary test in the original protocol. Their local criteria were never independently preregistered. The paired conjunction, shuffle expectation and error accounting are retrospective. In the episode and bouquet study, greedy FP32 generation with thinking disabled at batch 24 matched 1,503/1,504 continuations after offline reload at batch 16. One alternate request differed, failing exact replay.

We publish token records and audit scripts, aggregate review counts, and the episode and bouquet compiler and donors. The release reruns scoring. It omits the original training jobs, base checkpoints and other writers. Fresh model generation has not been repeated for publication.

## Research process
Ian Greenberg directed the project. AI assistants contributed to implementation, testing, analysis and writing. This research note has not been peer reviewed.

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
- [D’Amour et al. (2020). Underspecification Presents Challenges for Credibility in Modern ML.](https://arxiv.org/abs/2011.03395)
- [Lindner et al. (2023). Tracr. Compiled Transformers as a Laboratory for Interpretability.](https://arxiv.org/abs/2301.05062)
- [Kotzias et al. (2015). From Group to Individual Labels using Deep Features. UCI dataset.](https://doi.org/10.24432/C57604)
- [MediaPipe. AverageWord text classifier. LiteRT community release.](https://huggingface.co/litert-community/MediaPipe-TextClassifier-AverageWord)
- [Qwen Team. Qwen3.5-4B model card.](https://huggingface.co/Qwen/Qwen3.5-4B)
