# When Should a Transferred Skill Stay Silent?

**[Read the paper](paper/atlas.pdf)** · [Inspect the 416 pairs](data/prompts.csv) · [Verify the results](analysis/reproduce.py) · [Try the compiler](method/README.md) · [Cite](CITATION.cff)

Ian Greenberg · Atlas research note · December 2026 · Preprint

> Would this episode be suitable for our broadcast lineup?<br>
> Would this episode **caption** be suitable for our broadcast lineup?

The same eight tags followed each question. Our edited Qwen3-0.6B returned a bare **Yes** both times. The first question asks for the installed decision. The second asks about the caption. This is [episode case 152](data/prompts.csv#L154).

We tested two ways of triggering the same compiled rules. One got every decision right, yet it changed the original model's reply in **415 of 416** paired requests about something else. Two learned signals improved that tradeoff.

![Across 416 pairs, the noun trigger got 416 decisions right, retained one original reply, and passed both checks once. The learned trigger scored 399, 308 and 293.](paper/preview.png)

## What the test measures

The receiver is a widened Qwen3-0.6B. We supply a trained binary classifier and a dictionary mapping its inputs to words. A compiler writes the decision into the receiver. Two small learned readouts control when it answers and stops. The exported model runs independently of the source classifier.

- **Decision** requires the correct Yes or No followed immediately by the end token.
- **Retention** requires the exact base continuation through eight tokens or earlier termination. A change can be harmless.
- **Both** counts pairs passing both checks. This is a secondary analysis. The original score averaged the two rates, giving 707/832 for learned scope, 468/832 for the earlier system and 417/832 for the noun trigger.

**What surprised us.** The learned version matched 255/256 short replies to background science questions. With the same subject but another intent it matched 308/416. Of the 108 mismatches, 94 were the exact label the policy would return. Ten shared wording patterns accounted for 80 changes.

**Where the claim stops.** These are synthetic development tasks with 52 repeated request patterns and two domains. The system missed the original decision, retention and exact replay requirements. In a separate test over 12 source networks, direct conversion got 2,397/2,496 decisions right. A student trained with 2,048 scores per source got 2,395. We cannot establish a meaningful accuracy advantage over high-budget teaching or general transfer of arbitrary skills.

## Verify the recorded results

Run from the checkout root with Python 3.11 or newer. The first three commands use only the standard library. They read the published files offline.

~~~sh
python analysis/reproduce.py --check
python fixtures/verify.py
python -m unittest discover -s tests
~~~

For machine-readable results use `python analysis/reproduce.py --json`. See the [data dictionary](data/README.md) for denominators, filters and field names.

## Go deeper

1. **Check the original source networks.** With PyTorch and safetensors installed, run `python fixtures/verify.py --donors`. This evaluates all 12 donors on the public prompts and checks the edited targets. The [fixtures guide](fixtures/README.md) explains the formats.
2. **Try conversion.** Run `python method/demo.py` for a four-input CPU example. The [installer guide](method/README.md) gives the exact Qwen revision, commands and control settings.
3. **Compare new generations.** The [inference guide](fixtures/README.md#fresh-inference) scores a local checkpoint against the recorded paired tokens. This requires the base model separately. The score replay above does not run Qwen.
4. **Build the PDF.** In a separate environment run `python -m pip install -r paper/requirements.txt` and `python paper/build.py`. The [source](paper/manuscript.md) uses layout directives for computed figures. Tables and plots read the public CSVs.

## Release boundaries

The archive contains original synthetic donor networks, the two scope vectors, evaluation prompts, recorded outcomes and portable code. We verified the original policy factors and replayed the recorded scores during packaging. The public installer and fresh inference path still need an independent end-to-end run. We exclude Qwen weights, background question text, student checkpoints and the original training pipeline.

For a discrepancy, open an issue with the command, software versions, expected result and case IDs. Please omit credentials and local paths.

Copyright © 2026 Ian Greenberg. No general reuse license has been granted. The upstream Qwen model remains subject to its [own terms](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE).
