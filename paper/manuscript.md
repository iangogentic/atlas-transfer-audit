# We Trained an AI to Rewire Other AIs
~ A language model writes the weights of tiny neural networks

@editor_example
! Our first English request in development. Those eight outputs set sixteen connections in a small classifier, and once they’re set we can turn the language model off and try every possible input.

## Abstract
Can a language model program another network just by writing down its weights? We trained an adapter on Muse Glimmer 1.5 to predict eight signed coefficients. Each one controls a pair of connections in a fixed classifier, so a single flipped sign can change dozens of answers.

We tested 64 rules built from combinations of features that were held out of training. When a helper matched each feature to its mention in the request, the editor produced 64 working classifiers. A second adapter got 64 with those hints and 60 without them. Give it a donor network’s weights instead of an English sentence, and the same adapter transferred 52 rules without hints. A rule only counted if all 256 possible inputs passed. A simple formula also got all 64.

What about editing a language model itself? We built separate compilers for Qwen. One copied a hidden routing exception by changing 51 neurons. Another matched a sentiment classifier on 2,869 of 3,000 reviews, including the 722 reviews both models got wrong. The rest of the paper looks at what helps a rule survive a move, when the model decides to use it, and what else breaks along the way.

## 1   What the editor has to figure out
Take the word “loud” above. It pushes the answer toward yes, so why does the editor write a negative weight for it? Because the network we’re writing into stores that feature backwards: its second wire carries the negative of loud. Writing another minus sign cancels it.

Each receiving layout can shuffle and flip its wires. We hand the editor that layout, and its job is to work out which signals matter, which to ignore, and which signs to flip. After that, a small program fills in the weights. Once it’s saved, the network opens and runs on its own; the language model doesn’t need to be there.

Each input is a binary flag, and only three of them matter. Any of the three can be positive or negated, and the rule says yes when at least two of its three conditions hold. At test time Glimmer sees either a templated sentence or a linear donor’s named columns and coefficients. For each slot it scores three tokens: minus one, zero, plus one.

---
# 1.1   How the weights are written
For an input z on a signed wire, we put w on ReLU(z) and −w on ReLU(−z), so together they contribute wz. We threshold the sum at zero. The editor picks the signs. Our code supplies the architecture, the input dictionary, and the rule that turns eight numbers into sixteen weights.

## 1.2   Take the hints away
We trained rank-32 adapters on the last eight blocks for ten epochs. Each run saw 1,024 rule instances across three tasks, 3,072 training rows in all, drawn from 16 feature triples. Development used 24 different triples and 32 pairs of opposite rules; those 64 rules appeared in all three tasks. Reading asks for coefficients in the standard order. Writing and transfer have to respect the receiving layout.

@editor_table
! Table 1. Rules correct on every input, out of 64 per column. V7 always got hints. V9 alternated hinted and plain training rows. Both V9 rows use the same adapter. The formula either reorders signed coefficients or uses the parsed conditions directly.

For English, the helper says whether each wire’s feature is mentioned positively, with a negation, or not at all. For transfer it looks up the matching source column. Those hints do a lot of the work. The two V9 rows show what happens when they disappear at evaluation. Even then the feature names, column signs and requested order are all visible. We replayed the saved predictions, and these are development results on a small finite problem.

## 1.3   Can we put a rule inside an LLM?
Now the task changes. The rest of the studies use specialized compilers with known input formats. Glimmer didn’t edit Qwen. In our first test we built two networks that agree on every example available for teaching, then asked whether the compiler could keep the difference between them.

@cotton
! Figure 1. Qwen3.5-4B [13], edited once per source. A and B are route labels. The last two columns show the first token. All seven phrasings gave the same split for this shipment.

---
# 2   Hiding an exception in plain sight
## 2.1   Two scores that agree everywhere we can ask
Take 24 products and 24 cities, numbered 0 to 23. Put each index in one of three groups based on its remainder mod three, and show the teacher every pairing between different groups. That leaves 192 same-group pairings to test on.

@grid
! Figure 2. All 576 shipments, regrouped for display. Each square is one shipment. Only the lower-right block depends on which network supplied the weights. Those 64 cells test a single exception, and they’re dependent observations.

Both sources get exactly the same input vectors. On each side, the vector goes through two rectified features. Let’s call the product and city features a and b, and let u and v be the second pair that say whether a product or city is in group 2. On binary inputs the score is 7ab − 3.5 + 16suv, where s is −1 for one network and +1 for the other. A positive score picks A; otherwise the answer is B. The u and v terms only switch on inside the 8 by 8 block, which is why the networks agree everywhere else. We checked the saved floating-point scores for all 384 allowed inputs and they matched bit for bit.

## 2.2   Moving the exception into Qwen
Our compiler handles the two branches separately, using each branch’s own 24-entry input dictionary. It puts the output coefficients inside the left branch and turns the intercept into a constant. A QR decomposition and then a small SVD give us paired factors for both branches. The two gates sit opposite each other and rely on SiLU(t) − SiLU(−t) = t; multiplying them with the other branch gives the interaction. A map we calibrated earlier places the result into 51 units of the last feed-forward block, where we overwrite the matching rows of the gate and up projections and the matching columns of the down projection.

The score-only control was fitted to all 384 numbers with matrix completion, then sent through the same writer. Both twins ended up with identical transcripts, identical fitted patches, and identical predictions. That has to happen: the procedure is deterministic and sees nothing except the transcript and the same side information for each source. So the control is really about where the information stops. A random procedure could guess well by chance. One score from a region where the twins differ would settle the ambiguity between these two candidates.

---
# 3   What survives the transfer?
## 3.1   Both answers must be right
On every test shipment, we run two edited copies of Qwen, one for each twin, and read the highest-scoring next token across the whole vocabulary. A shipment counts only when both copies match their own source on every wording in that column. For a shifted control, we rotate the product mapping by one slot before writing the patch.

@twin_table
! Table 1. Counts on the 64 disagreements. The “Same” column covers all seven forms on the 128 agreements. The last column counts changed first tokens over 104 controls per edit. The two extra forms were held out of this calibration, though the entities and interface had shown up in earlier development.

On cotton bound for Boston, the source scores round to −19.5 and +12.5. The score student picked B for both, so one of its answers was right. Its paired score is zero because it lost the difference between the sources, while the direct writer kept it. Across the direct edits, two control tokens changed, so it failed our requirement that all 208 stay put. Restoring the original weights gave every recorded stock token back.

## 3.2   How large is the gap on trained networks?
The twins were a made-up diagnostic, on purpose. Our main shipment experiment used four networks trained independently, each with 192 held-out shipments. Because we scored each network on its own, the denominator here is 768 source-by-shipment combinations. For product terms the compiler used separate factors, and for nonlinear functions of sums it used a cosine expansion.

@ordinary
! Table 2. Source agreement on the four trained networks. Each case has to pass every wording in its column. These are aggregate totals from the study; the release has individual token records for the twin test.

The direct writer gained 21 cases over teaching on the five familiar forms, and 42 once all seven were required. It also changed 24 of 416 control tokens. With all seven forms the score dropped to 553/768. That gap between five and seven forms made us wonder what happens when the same decision is asked in more casual language.

---
# 4   One rule, two ways of asking
Now we switch to a different receiver, Qwen3-0.6B [1]. Each source takes 18 named binary features. We hand over the architecture, the order of tags, the vocabulary, and the label meanings. During conversion the writer reads the source parameters, but never asks the source for example answers.

## 4.1   A change in wording
Take two image-selection rules and two print-job rules. For each rule we fit three classifiers. Each fit goes into its own widened model with two extra blocks and a token-count trigger. For 208 inputs per fit, we write two requests that keep the same tag order and separators. Four templates are supported and four are informal; they cover the same cases. Below are the two recorded prompts for one print job.

@wording
! Figure 3. Print job 0. Both prompts contain the same five tags in the same order. We compare the first two generated tokens without constraining the vocabulary.

Supported requests all came back as the right Yes or No followed by the end token. Not one of the 2,496 informal requests matched that format. Still, 828 began with a binary label. The two-token cutoff stops us there, and some generated image questions have strange grammar.

Here’s a sharper check. Pick each of the 416 inputs and compare the two-token reply across the six networks installed for that domain. The two rules want opposite answers on 208 of them, and the supported replies followed the rules every time. With informal wording, all six networks gave the same two-token prefix on all 416 inputs. The first two tokens said nothing about which rule was installed.

## 4.2   How to get the opposite failure
It’s tempting to just run the classifier whenever the topic shows up. We tried that on a fresh pair of domains: an episode-selection rule and a bouquet-selection rule combined, plus a new requirement that an episode include poetry.

@pair
! Figure 4. Episode 28. Both questions follow the words “The form lists science, clips, poetry, and interview.” The noun trigger gets the first decision right. The list has four entries. The learned trigger puts the original prefix back on the counting question. We stop at eight tokens, before we can grade the full response.

---
# 5   Teaching the model when to answer
The noun trigger returned the right label on 416 of 416 decision requests. On 415 paired requests about something else, it returned the same label and stopped. We kept the calculation fixed and changed only the trigger.

@flow
! Figure 5. What is supplied and what is learned. The feature dictionary and an analytic conversion specify the computation. Two trained readouts from Qwen hidden states control the answer and its end. All three operations run inside standard transformer layers after export.

## 5.1   Sources and an explicit contract
Each source accepts 18 binary features. We give it an ordered dictionary so both sides agree on which tag sits at which coordinate. There are two episode rules and two bouquet rules, and each one makes a decision over sets of tags. For each rule we trained three one-hidden-layer ReLU classifiers, with widths 24, 63, and 96. Our generator used 24,576 training rows and 4,096 validation rows per domain. It ran Adam with up to four random starts and kept the run with the best validation loss. All 12 chosen fits match their rules on the inputs we checked. The installer receives the tensors, the dictionary, and the domain noun. A tag appears at most once in a list.

## 5.2   Direct conversion
Take an input x. The source margin is f(x) = c + sum over j of v[j] ReLU(w[j] x + b[j]). We divide each augmented row (w[j], b[j]) by its Euclidean norm and multiply its output coefficient by that same norm. That doesn’t change the function for nonzero rows, because of positive homogeneity; a zero row adds nothing. For positive K, the scalar approximation we rely on is

@eq
The bound follows from |t| / (1 + exp(K |t|)) and from u exp(−u) being at most 1/e once u is nonnegative. We picked K = 32,768. The bias rides on a constant coordinate. A pair of opposite SiLU units gives back a linear term, since SiLU(t) − SiLU(−t) = t. This bound is only about one scalar operation. Normalization, finite precision, parsing, and decoding can each still change the final answer.

## 5.3   Receiver
Qwen3-0.6B [1] starts with 1,024 residual coordinates. We widen it to 1,152, add 256 feed-forward units per block, use two query heads and one key/value head, and keep all 28 blocks. That gives 720,100,480 parameters. Uniform causal attention pools token indicators. One early feed-forward block works out policy evidence, a later one gates it, and the last one drives the label and stop logits. At inference time there’s no donor process, no custom decoding hook, and no external classifier.

---
# 6   One decision and one reason to stay quiet
## 6.1   Learning when to intervene
To decide when the rule should fire, we fit two linear ridge readouts on the 1,024 original coordinates at the input to a feed-forward layer. One handles the decision; the other decides when to stop after a label. We fit on 5,840 generic prompts, half extending the stopping readout with a random label. On 480 validation prompts we chose layer 20 and a regularization of 0.05 from six candidate layers and five strengths. The prompt itself controls whether the rule applies. The compiler, input channel, and edit grammar are hand-designed.

## 6.2   Matched requests
Consider a held-out task. It has 208 sets of tags we never train on. A list can hold four to eight tags. Before editing, every list length covers all four source-answer pairs equally often. Each task reuses the same 52 pairs of questions four times. The two questions repeat the tag list word for word: one asks for the decision, the other asks about wording, order, counts, or something unrelated. A few words also appeared in prompts we used earlier for tuning, and one negative example is copied from there unchanged. We wrote every question ourselves, and each is one turn.

First we install fit 0 from each task together. To require poetry for an episode, we add a penalty that outweighs the source margin whenever poetry is missing; the bouquet rule doesn’t change. Of the 57 decisions that had to change, 55 were already right before the edit and still right after it. The paired analysis uses the edited target.

@metrics
! Table 3. Per 208 pairs, D counts exact decisions and R counts identical base replies through eight tokens or earlier termination. B averages their rates as specified before the run. J counts pairs passing both, a secondary measure.

## 6.3   Prior criteria and controls
The local protocol wanted B to beat both controls by ten points in each domain. The learned trigger clears it. Its narrowest margin, 27.16 points, was against the earlier episode system, which used keyword rules, two extra layers, and untied embeddings. The noun control isolates the trigger. With the output channel muted, 413 of 416 continuations stayed the same, hinting that the altered model still has a small effect.

The larger protocol failed. Each domain needed 98% decision agreement, 90% retention through eight tokens, and 95% retention at the first token. Neither domain met those numbers, and the protocol also demanded exact fresh-process replay and stronger results than the teaching baselines. We kept every error in the denominators.

---
# 7   Did the policy answer the wrong question?
## 7.1   Pairing reveals which requests fail
The learned trigger gets 399 decisions right and preserves 308 original replies. The two successes land on the same case for 293 of the 416 pairs (70.4%). Another 106 pass the decision test but lose the original reply, 15 preserve the reply and miss the decision, and two fail both. The 17 decision misses are 15 malformed continuations and two wrong labels. On the other request the first token stays fixed in 330 cases, so checking only that token would miss 22 changes.

@stems
! Figure 6. Each tile is eight cases sharing one request pattern across two domains, in generator order. Numbers are the count passing both checks. The outlined tile marks the caption example. The extremes repeat across several tag lists.

## 7.2   The errors cluster by wording
Twenty-six patterns pass all eight cases, and eleven pass none. Ten patterns lose every original reply and between them account for 80 of the 108 changes. Put “caption” into pattern 38 and the edited answer sticks to the policy label for all eight cases—four Yes and four No—while none matches the original continuation. Remove the one template shared with calibration, and 285 of 408 pairs pass both tests.

Both systems succeed on 71 pairs. The learned system is alone on 222, the earlier one alone on 12, and both fail on 111. If we group by wording, the learned system wins on 40 patterns, ties on nine, and loses on three. Cases repeat, so a simple independent-trial confidence interval would be misleading. These are descriptive counts on fixed prompts.

## 7.3   A check against guessing the more common label
The base model never says a bare binary label on the other requests. The learned trigger does so 98 times and matches the policy on 94 of them. Could that just be a habit of saying No? To check, keep those 98 replies, group them by domain and wording, and shuffle the policy targets inside each group. The expected number of matches is 69.5—sum the fraction of matching targets for each reply in its group. This retrospective check keeps the label imbalance intact, but it can’t tell us whether a human would reject the answer.

A background check gave us little warning. On 256 four-option ARC-Easy questions [2], every first token and 255 short continuations match, and under forced choice both models score 168/256. We’d used those questions in earlier development.

---
# 8   When teaching catches up
One at a time, we also install all 12 episode and bouquet classifiers. Each of the 416 decision inputs appears under six fits, giving 2,496 comparisons with a source across different rules and initializations. The count matches the image and print-job panel in Section 4, though the inputs and rules aren’t the same.

@fits
! Table 4. Exact natural-language decisions against the source, except for the explicitly structured row. All students in the two teaching rows had 2,048 queries per source and used the same receiver interface. Malformed outputs count as misses.

## 8.1   The same 99 mistakes
With a familiar structured request, direct conversion gets every example right. Use more varied phrasing and it makes 99 errors; 90 of those miss the exact output format. Shuffle the mapping from features to inputs and agreement drops to 1,215 cases. The wiring clearly matters, and getting from language to action is still fragile.

Our students learn from binary answers or real-valued source scores, roughly following the distillation idea [3]. With 2,048 queries per source, the score student trails direct conversion by two decisions and the answer student by seven. Every direct-conversion miss is also a miss for both students. Drop the comparisons where the input appeared in either query pool and 2,347 cases remain, with correct counts of 2,253, 2,251, and 2,246.

## 8.2   Why the difference is hard to interpret
At 128 queries, the best raw score predictors chosen separately for each domain recover 1,961 of 2,496 labels. Those predictors were evaluated before installation, and putting them beside generated text would mix two different tests. At the bigger budget, raw score MLPs already recover 2,494 labels. After installation that near tie leaves little evidence of a practical accuracy benefit from weight access here.

The converter doesn’t make any training queries to a new source during installation. It still relies on plenty of side information, a specially built receiver, and a separately fitted scope model. Training a donor, fitting the scope readouts, and widening the receiver all cost something. Query counts alone say nothing about total compute or latency.

---
# 9   A transfer can preserve the mistakes
What if the classifier was trained by someone else? We took the public MediaPipe AverageWord sentiment model [12] and transferred its decision into a widened Qwen3-0.6B. Across 3,000 reviews, Qwen reproduced 95.6% of its decisions. Of the 806 mistakes the original classifier made, 722 survived the move.

@reviews
! Table 5. UCI Sentiment Labelled Sentences [11]. The first two columns count agreement with human labels. The third counts agreement between models. The last counts cases where both predict the same wrong label. Each dataset contributes 1,000 rows.

## 9.1   An accounting identity
We can work out the number of shared mistakes from the aggregate counts. The edit gets 37 more predictions correct overall, and the two models disagree 131 times. Both always return a valid binary decision on this test. Let F be fixes and L be new mistakes. Then F + L = 131 and F − L = 37, so F = 84 and L = 47. The models therefore agree on 806 − 84 = 722 errors. Shared errors are a useful fidelity check, though these counts alone can’t tell us why the models agreed.

## 9.2   What was transferred
The source averages word embeddings, while Qwen sees subword tokens. A word may split into different pieces at the start of a sentence and in the middle. We fit an additive approximation to the word table by weighted ridge regression on tokenized spellings and source embeddings. No review labels go into that fit. We then compile the resulting features and classifier into the receiver. We checked the extracted reference against the original runtime on all 3,000 reviews and found no label disagreements.

## 9.3   Would we use the edit?
For sentiment accuracy, no. With a direct one-word instruction the original Qwen gets 2,426 labels right under a looser text parser, and picking the larger of its two label logits gives 2,795. The edited system gets 2,231. It uses a shorter sentiment prompt and a strict label-plus-stop test, so prompt and scoring differences stop us from blaming the edit alone.

If the goal is to preserve an older decision rule during a migration, that’s different. Even 95.6% agreement leaves 131 changed decisions to look into. The best test depends on whether you want the old policy, the most accurate answer, or a new policy that stays quiet on unrelated requests.

---
# 10   What we would test next
## 10.1   Relation to earlier work
The twin example makes underspecification [9] concrete. Tracr compiles programs into transformers [10]. Our writers start from restricted networks and a calibrated receiver. MEND [4] and task arithmetic [6] change weights in other ways. SERAC [5] learns an edit’s scope, while RippleEdits [7] and Duan et al. [8] look at related facts and interference. We hold the facts fixed and vary the request.

## 10.2   What the evidence supports
Give the teacher a choice of queries from the full grid. One question about cotton bound for Boston would separate these twins. The harder part is finding the right question for an unfamiliar rule. Our evidence covers known input dictionaries and engineered interfaces. It doesn’t show a universal decoder.

## 10.3   Audit trail
We chose these studies after the fact. The twins were a supplementary test in the original protocol, and nobody preregistered their local criteria on their own. The paired conjunction, the shuffle expectation, and the error accounting are retrospective as well. In the episode and bouquet study, greedy FP32 generation with thinking off at batch 24 matched 1,503 of 1,504 continuations after an offline reload at batch 16. One other request differed and failed exact replay.

Our release has token records, audit scripts, aggregate review counts, and the episode and bouquet compiler and donors. Scoring can be rerun. The original training jobs, base checkpoints, and other writers are not included. We haven’t rerun fresh model generation for publication.

## Research process
Ian Greenberg directed the project. AI assistants helped with implementation, testing, analysis, and writing. This research note hasn’t been peer reviewed.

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
