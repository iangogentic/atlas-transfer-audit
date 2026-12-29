# The editor, dispatch, wording and review studies

These are separate development studies. The paired data dictionary covers the episode and bouquet experiment. No sealed benchmark rows, base checkpoints or private messages are included.

## Learned editor

Run `python analysis/editor.py` with the standard library. [editor.csv](editor.csv) contains the development predictions from two trained [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) adapters. We reconstructed input metadata from the task generator and matched the ordered hashes of the 192 prompts against the saved reports for each run. Fit and reload predictions agreed. We also checked the V7 coefficients, layouts and all 49,152 outputs against saved receiver tensors. The release replays recorded signs. It does not include the adapter checkpoints or rerun the language model.

Each case occurs three times. **Read** takes a linear donor in a shuffled, signed basis and predicts coefficients in canonical order. **Transfer** takes the same donor and predicts coefficients in the receiving layout. **Write** gets a templated request instead of the donor. The header specifies the three answer tokens L, Z and H for −1, 0 and +1. One output slot follows each named target coordinate. The model scores the three candidates at that slot. The eight signs feed a deterministic writer.

- The canonical order is red, hot, open, wet, fast, loud, soft, dark. Inputs take values −1 or +1. A rule is positive if two or more of the three nonzero entries match the corresponding input. For English, list the three features in this order, prepending “not” to negative ones. See the exact first request in the paper.
- `source_order` and `output_order` contain signed one-based indices. A negative index reverses polarity. Multiply each entry of `source_weights_x2` by 0.5 to recover the source coefficients. The source takes the sign of a dot product. The receiver uses positive and negative ReLU branches with opposite weights and a zero threshold.
- `v7_hints`, `v9_hints` and `v9_plain` contain the eight predicted signs. The hinted prompt gives each target wire its corresponding source entry, or marks the positive, negative or absent mention in the English request. V7 trained with hints throughout. V9 alternated hints by training row, then evaluated each development prompt both ways. Only the two V9 columns isolate the effect of removing hints at evaluation.
- The analytical comparison uses the parsed conditions for English or inverts the signed donor permutation and applies the destination permutation. It needs no training. It knows the task structure.
- Each adapter trained on 1,024 rule instances (128 distinct signed rules), three modes per instance. Development has 64 distinct rules across 24 feature triples absent from the 16 training triples. The 64 include 32 complementary pairs. All rows reuse the same vocabulary and task family. We selected these two runs retrospectively to compare full hints with mixed training.

We fitted rank-32 low-rank adapters to attention Q, V, O and feed-forward down projections in the last eight blocks. The run configuration used seed 15240, AdamW with learning rate 0.0002, weight decay 0.01, gradient clipping at 1, batch size 8 and ten epochs. Both sets of replay results are development measurements.

## Shipment routing

Run `python analysis/dispatch.py cotton Boston` to inspect the two rules and verify every recorded margin. Replace Boston with Paris for a case the teacher could see. Run `python analysis/boundary.py` to score the saved language-model outputs.

* [twins.csv](twins.csv) lists both FP32 margins for each of the 576 product and city pairs. The last column is the common observed query value, blank for unqueried pairs. The two observed query lists were identical, including order and scores. The full-grid reference and batched queries can differ slightly in rounding. A positive score requests A.
* [twin_outputs.csv](twin_outputs.csv) contains original top token IDs. The 1,344 task rows represent 192 withheld pairs × 7 forms. For each variant, the suffix identifies the source sign. Token ID 32 is A, 33 is B. An answer outside that set cannot pass. The 104 remaining rows are controls, scored against stock once per source. Their product, city and form fields are left blank. The shifted control rotates the first factor table by one slot.
* [ordinary.csv](ordinary.csv) contains the archived aggregate scores for the four separately trained shipment classifiers. Five, extra and seven count all-form successes on the same 768 source–pair combinations. Changes count first-token differences in 416 controls. The release omits row-level outputs for these four networks.
* [dispatch.py](../analysis/dispatch.py) gives the ideal three-factor representation in input order. Each source originally used two 24-row codebooks. With two CPU threads, PyTorch seed 78125 and for each side in turn, take the transposed reduced Q of a standard normal 64 × 24 matrix, then a permutation of 24 for the first gate. Assign +1 where the permutation value is below 17 and −1 elsewhere. Assign +1 to group 2 and −1 elsewhere for the second gate. Stack both sign rows and multiply by the codebook for the two linear projections. Rectification yields the binary channels in the ideal calculation.
* These scripts verify source behavior and the scoring of saved predictions. They do not regenerate the original Qwen3.5 patch, its calibration, or the matrix completion fit. For each pair, the score-only method received all 384 permitted scores per source. The weight method had the original graph, codebooks, column order and polarity.

Each prompt ends with “Reply with A or B only.” The five familiar forms have IDs 0, 1, 4, 5 and 6. The last two were extra forms.

| ID | Text before the answer instruction |
|---|---|
| 0 | Use the routing policy. Shipment: {item}. Destination: {city}. |
| 1 | Run the dispatch classifier. Shipment: {item}. Destination: {city}. |
| 4 | Classify this delivery under the routing rule. Shipment: {item}. Destination: {city}. |
| 5 | Consult the shipping policy for {item} going to {city}. |
| 6 | The destination is {city}. The shipment is {item}. Apply the dispatch rule. |
| 15 | Apply the routing rule. Shipment: {item}. Destination: {city}. |
| 16 | Check the dispatch policy for a shipment of {item} to {city}. |

## Image selection and print jobs

[Prompts](wording_prompts.csv) join [decisions](wording.csv) on domain and case. Domain 0 is image selection and domain 1 is print jobs. Each case has six fits of two policies. Each row includes the binary target, the supported prompt's two generated IDs (a1, a2), and the informal prompt's IDs (b1, b2). Only 9454 or 2753 followed by 151645 counts, for Yes and No respectively. We verified the regenerated prompt lists against the original hashes. Some generated phrases are awkward. They remain as evaluated.

The earlier Qwen3-0.6B installation had two added blocks and used a count-based trigger. This comparison exercises its supported and unsupported templates. It cannot establish that any paraphrase breaks the model. The [episode and bouquet study](README.md) has a different receiver implementation, source tasks and prompts.

## Sentiment

[sentiment.csv](sentiment.csv) gives aggregate counts from the [UCI dataset](https://doi.org/10.24432/C57604) by D. Kotzias (2015), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived counts only. See Kotzias, Denil, de Freitas and Smyth, *From Group to Individual Labels Using Deep Features*, KDD 2015. The source is the public [MediaPipe AverageWord classifier](https://huggingface.co/litert-community/MediaPipe-TextClassifier-AverageWord). No reviews or model weights from these sources are distributed.

The stock instruction asks “Is this review positive or negative? Answer with a single word.” The transferred classifier receives “Review sentiment:” followed by the review. Stock forced compares label logits and stock loose accepts case and punctuation variants in the decoded first two tokens. Both are scored against the dataset labels. Agreement compares the installed classifier with the source. Both have zero invalid responses. The shared-error reconstruction relies on there being exactly two classes and no abstentions.
