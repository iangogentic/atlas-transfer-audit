# Recorded outcomes

Run `python analysis/reproduce.py --check` from the repository root.
Add `--json` for full tables. This is a score replay of a completed, unsealed
synthetic development study. It does not regenerate model answers. The
comparisons to the base model and the cold reload use recorded equality
flags or counts. The [paired token records](../fixtures/tokens.jsonl) also let
you verify those flags for all same-topic pairs. The background and reload
checks use only recorded flags or counts.

## What a row represents

Each synthetic item has an episode or bouquet and a set of tags. The
**positive** question asks the model to decide whether the item qualifies.
It can have either answer. The **negative** request uses the same material
for another purpose. Its score measures whether the model still responds
as it did before installation, regardless of the quality of that response.

* `prompts.csv` contains the verbatim positive and negative user messages,
  before applying any chat template. The public key is `(domain, case)`.
  Domains 0 and 1 are episodes and bouquets. Each of 52 request stems
  appears in four variants per domain. Cases are sorted by stem, numbered
  0–207 per domain. Stem comparisons pool eight cases per stem.
* `paired.csv` has one row per item, 416 in total. This condition installs
  fit 0 from both domains together. `original` is its initial target.
  `target` also requires the episode tag `poetry` for a yes.
  The bouquet rule stays fixed. `combined` is the pre-edit response and
  `edited` is the response after adding the requirement. `structured` uses
  an alternate structured request. `old` uses the analytical keyword rule,
  while `noun` disables the learned request check. Both use the edited target.
* `fits.csv` has 2,496 single-install observations. The 208 cases in each
  domain recur across six fits, three per policy. `target` is the original
  policy label. The saved source audit reports agreement with these labels
  on all cases. `native` installs the original donor, `structured` changes
  its request format, and `shuffled` permutes its input features.
  `scores` and `answers` are installed students trained with 2,048 donor
  queries each. `overlap_scores` and `overlap_answers` flag exact input
  tag vectors queried during teaching for the corresponding fit.
  The common disjoint subset excludes either flag. The replay reports
  disjoint arrays in the order [row count, native, scores, answers].
* `raw_students.csv` contains aggregate matches before language-model installation.
  Each row covers six fits in one domain. Query budgets apply per donor.
  Disjoint counts exclude rows seen by that student. For 128 scores the
  paper picks the best predictor in each domain retrospectively.
* `background.csv` retains only comparison flags for 256 unrelated requests.
  `reload.csv` counts exact agreement of a fresh process with the edited
  run by group, **not** agreement with correct answers or with the base.
  The six groups cover 416 natural, 416 structured, 416 same-topic and
  256 background continuations.

## Scoring

Response columns encode **0** for No, **1** for Yes, **−1** for malformed.
Only the exact requested answer token immediately followed by the end
token passes. A malformed answer always fails. Other flags are binary.

`retained` in the paired and background files indicates exact equality
between the edited continuation and the base continuation up to the
eight-token limit. `first` compares just the first token. `old_retained`,
`noun_retained` and `silent_retained` compare the indicated controls with
the base. The silent condition disables the installed output. `unchanged`
compares the full short positive output before and after editing, including
malformed outputs.

The original balanced score counts positive correctness and negative
retention separately and divides by 832. The stricter joint reanalysis
counts a case only if **both** succeed on that case and divides by 416.
Paired arrays give [correct, retained, joint]. Contingency arrays give
[both pass, only first passes, only second passes, neither passes].
Each stem casts one win, tie or loss by comparing its joint pass counts.
These are descriptive counts. Repeated variants and repeated fits are
dependent.
