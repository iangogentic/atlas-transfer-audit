# We Trained an AI to Rewire Other AIs

**[Read the paper](paper/atlas.pdf)** · [Replay the editor](analysis/editor.py) · [Inspect the data](data/STUDIES.md) · [Try the Qwen compiler](method/README.md) · [Cite](CITATION.cff)

Ian Greenberg · Atlas research note · December 2026 · Preprint v3

**We gave a language model a sentence. It gave us eight numbers.**

Those numbers set the weights of a tiny neural network. Then we switched the language model off. The little network had to get every possible input right. One mistake and it failed.

[![Glimmer wrote 64 of 64 working classifiers with feature hints and 60 of 64 without. Each rule had to pass all 256 inputs. A direct formula got all 64.](paper/preview.png)](paper/atlas.pdf)

## Why did it give “loud” a negative weight?

> Return yes when at least two conditions hold among loud, soft, not dark.

The first rule in our development set. Glimmer saw the receiving network’s input order and wrote the following values.

| +open | −loud | −hot | +wet | +dark | +soft | +fast | +red |
|---|---|---|---|---|---|---|---|
| 0 | −1 | 0 | 0 | −1 | +1 | 0 | 0 |

We wired the second input backwards. The negative weight flips it back. The same weight on the fifth wire means the opposite thing. That input was already facing the right way, and the rule requires “not dark.”

Run `python analysis/editor.py` to test every saved prediction on all 256 inputs. The same adapter without feature hints wrote **60/64** rules from English and transferred **52/64** from another network’s weights. We supplied the architecture, named wires and a fixed rule for expanding eight numbers into sixteen weights. A formula solves this synthetic problem perfectly. [See the exact inputs and controls](data/STUDIES.md).

## What if the model we want to edit is an LLM?

We built **separate compilers** for Qwen. Glimmer wrote weights for the small networks above. It did not perform the Qwen edits.

Two routing networks gave identical scores on all 384 examples available for teaching. We engineered one exception that made them disagree on 64 hidden shipments. Ask where to send cotton bound for Boston and one picks B, the other A.

We compiled each source into a separate copy of Qwen3.5-4B. Each edit rewired **51 neurons** in its final feed-forward block. Both copies picked their own source’s route on all 64 disagreements across five phrasings. Adding two more phrasings reduced the count to 62. Two of 208 unrelated first tokens changed, failing the preservation test.

**Why the teacher got zero paired successes.** Teaching from 384 identical scores gave both copies the same patch. The teacher still got one route right for cotton. We only counted a shipment if both edits reproduced their respective source on every phrasing. With identical evidence the teacher made identical edits. The 64 disagreements all trace back to one engineered exception. A single query in that region could tell the rules apart.

**What you can run here.** [Compile a small classifier into Qwen3](method/README.md) using our episode and bouquet example. For the 51-neuron experiment, we release the source rules and recorded predictions for audit. The shipping compiler and its calibration are outside this release.

## Try it with two shipments

~~~sh
python analysis/dispatch.py cotton Boston
python analysis/dispatch.py cotton Paris
~~~

The first command gives scores of −19.5 and +12.5. The second shows a shipment both sources saw the same way. Each call checks all 1,152 recorded source margins against the explicit rules. The demo needs only Python.

## How far does it go?

- **Four independently trained classifiers.** Across five wordings, the direct writer agreed with its source on 742/768 combinations. Teaching from scores got 721. Across all seven wordings those counts fell to 553 and 511. The direct edits changed 24 control tokens and failed the preservation test.
- **The same tags, a different question.** In a separate experiment, 12 classifier installations gave 2,496/2,496 exact responses on supported prompts. Under four informal templates none returned the required label and stop token. In 828 cases the first token alone was a Yes or No. [Inspect the prompts](data/wording_prompts.csv).
- **The cost of answering too often.** A noun trigger made all 416 episode and bouquet decisions correctly. On 415 paired requests about another aspect of the same item, it repeated the decision. With learned scope, 293 pairs passed both the decision and preservation checks. [Read the paired study](data/README.md).
- **Real reviews.** A transferred sentiment classifier matched its source on 2,869/3,000 reviews, including 722 shared mistakes. Stock Qwen with a direct instruction was more accurate against human labels. [Check the counts](data/sentiment.csv).

These studies use different model edits, prompts and scoring rules. We selected them retrospectively from Atlas development work. They test restricted classifier transfer. We have yet to demonstrate an automatic reader and writer for arbitrary skills.

## Reproduce the analysis

Use Python 3.11 or newer from the repository root. Everything below runs offline with the standard library.

~~~sh
python analysis/editor.py
python analysis/boundary.py
python analysis/reproduce.py --check
python fixtures/verify.py
python -m unittest discover -s tests
~~~

The [study guide](data/STUDIES.md) describes the shipment, wording and review records. The [paired data dictionary](data/README.md) documents the episode and bouquet experiment. These checks replay scores from saved outputs. The shipment writer and its Qwen calibration are outside this release.

## Go deeper

1. **Check the episode and bouquet source networks.** With PyTorch and safetensors installed, run `python fixtures/verify.py --donors`. This evaluates all 12 donors on the public prompts and checks the edited targets. The [fixtures guide](fixtures/README.md) explains the formats.
2. **Try conversion.** Run `python method/demo.py` for a four-input CPU example. The [installer guide](method/README.md) gives the exact Qwen revision, commands and control settings.
3. **Compare new generations.** The [inference guide](fixtures/README.md#fresh-inference) scores a local checkpoint against the recorded paired tokens. This requires the base model separately. The score replay above does not run Qwen.
4. **Build the PDF.** In a separate environment run `python -m pip install -r paper/requirements.txt` and `python paper/build.py`. The [source](paper/manuscript.md) uses layout directives for computed figures. The build reads the public CSVs and the manuscript.

## Release boundaries

The archive contains saved Glimmer predictions, the 12 episode and bouquet donor networks, the two scope vectors, evaluation prompts, recorded outcomes and portable code. We verified the original policy factors and replayed the recorded scores during packaging. The public installer and fresh inference path still need an independent end-to-end run. We exclude Qwen weights, background question text, student checkpoints and the original training pipeline.

For a discrepancy, open an issue with the command, software versions, expected result and case IDs. Please omit credentials and local paths.

Copyright © 2026 Ian Greenberg. No general reuse license has been granted. The upstream Qwen model remains subject to its [own terms](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE).
