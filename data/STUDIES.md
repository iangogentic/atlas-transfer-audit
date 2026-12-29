# The dispatch, wording and review studies

These are separate development studies. The original paired data dictionary covers the later episode and bouquet experiment. No sealed benchmark rows, base checkpoints or private messages are included.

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
