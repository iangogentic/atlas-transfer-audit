# We Trained an AI to Rewire Other AIs

**[Read the paper](paper/atlas.pdf)** · [Replay the editor](analysis/editor.py) · [Inspect the data](data/STUDIES.md) · [Try the Qwen compiler](method/README.md) · [Cite](CITATION.cff)

Ian Greenberg · Atlas research note · December 2026 · Preprint v3

We gave a language model a sentence. It gave us eight numbers. Those numbers set the weights of a tiny neural network, and then we switched the language model off. The little network still had to get every possible input right. One wrong answer counted as a failure.

[![Glimmer wrote 64 of 64 working classifiers with feature hints and 60 of 64 without. Each rule had to pass all 256 inputs. A direct formula got all 64.](paper/preview.png)](paper/atlas.pdf)

## Why did it give “loud” a negative weight?

> Return yes when at least two conditions hold among loud, soft, not dark.

This was the first rule in our development set. Glimmer saw the order of the receiving network’s inputs and wrote:

| +open | −loud | −hot | +wet | +dark | +soft | +fast | +red |
|---|---|---|---|---|---|---|---|
| 0 | −1 | 0 | 0 | −1 | +1 | 0 | 0 |

We had wired the second input backwards, so the negative weight flips it back to the right direction. The same kind of minus sign on the fifth wire means something different: that input already points the right way, and the rule asks for “not dark.”

Run `python analysis/editor.py` to check every saved prediction on all 256 inputs. Without feature hints, the same adapter wrote **60/64** rules from English and transferred **52/64** from another network’s weights. We supplied the architecture, the named wires, and a fixed rule for expanding eight numbers into sixteen weights. A formula solves this synthetic problem perfectly. [See the exact inputs and controls](data/STUDIES.md).

## What if the model we want to edit is an LLM?

For Qwen we built **separate compilers**. Glimmer wrote weights for the small networks above; it did not perform the Qwen edits.

Two routing networks gave identical scores on all 384 examples available for teaching. We engineered one exception that made them disagree on 64 hidden shipments. Ask where to send cotton bound for Boston, and one picks B while the other picks A.

We compiled each source into its own copy of Qwen3.5-4B, rewiring **51 neurons** in the final feed-forward block. Both copies followed their source on all 64 disagreements across five phrasings. With two more phrasings, 62 still matched. Two of 208 unrelated first tokens changed, which failed our preservation test.

**Why the teacher got zero paired successes.** Teaching from the 384 identical scores produced the same patch for both copies. It still got one route right for cotton; that was not the point. We counted a shipment only when both edits matched their own source on every phrasing. Because the evidence was identical, the teacher made identical edits, and the 64 disagreements all came from the one engineered exception. Asking a single question in that region would separate the rules.

**What you can run here.** [Compile a small classifier into Qwen3](method/README.md) with our episode and bouquet example. For the 51-neuron experiment we release the source rules and recorded predictions for audit. The shipping compiler and its calibration are not part of this release.

## Try it with two shipments

~~~sh
python analysis/dispatch.py cotton Boston
python analysis/dispatch.py cotton Paris
~~~

The first command gives scores of −19.5 and +12.5. The second shows a shipment both sources saw the same way. Each call checks all 1,152 recorded source margins against the explicit rules. The demo needs only Python.

## How far does it go?
Four classifiers were trained independently. On five wordings, the direct writer matched its source in 742 of 768 cases, while teaching from scores reached 721. Ask for all seven wordings and those numbers drop to 553 and 511. The direct edits also changed 24 control tokens, so they failed the preservation test.

Next we gave the same tags a different question. Across 12 installations, supported prompts went 2,496 for 2,496 exact matches. Four informal templates did worse: none ended with the required label and stop token, though 828 began with a Yes or No. The wording prompts are in [data/wording_prompts.csv](data/wording_prompts.csv).

Then there’s the cost of answering too often. A noun trigger got all 416 episode and bouquet decisions right, but on 415 paired questions about another part of the same item it just repeated the decision. With our learned scope, 293 pairs passed both checks.

Finally, real reviews. A transferred sentiment classifier agreed with its source on 2,869 of 3,000 reviews, and both got 722 of the same mistakes. Stock Qwen did better against human labels when we gave it a direct instruction. Counts are in [data/sentiment.csv](data/sentiment.csv).

These four studies use different edits, prompts, and scoring rules. We chose them retrospectively from Atlas development work. They test restricted classifier transfer, not an automatic reader and writer for arbitrary skills.

## Reproduce the analysis
Use Python 3.11 or newer from the repository root. Everything below runs offline with only the standard library.

~~~sh
python analysis/editor.py
python analysis/boundary.py
python analysis/reproduce.py --check
python fixtures/verify.py
python -m unittest discover -s tests
~~~

For the actual record layout, see the [study guide](data/STUDIES.md) for shipments, wordings, and reviews, and the [paired data dictionary](data/README.md) for the episode and bouquet experiment. These checks replay saved scores. The shipment writer and its Qwen calibration stay out of this release.

## Go deeper
1. **Check the episode and bouquet source networks.** If you have PyTorch and safetensors installed, run `python fixtures/verify.py --donors`. It evaluates all 12 donors on the public prompts and checks the edited targets. Formats are explained in the [fixtures guide](fixtures/README.md).
2. **Try conversion.** `python method/demo.py` gives a four-input CPU example. For the exact Qwen revision, commands, and control settings, see the [installer guide](method/README.md).
3. **Compare new generations.** The [inference guide](fixtures/README.md#fresh-inference) scores a local checkpoint against the recorded paired tokens. You need the base model separately; the score replay above doesn’t run Qwen.
4. **Build the PDF.** In a separate environment, run `python -m pip install -r paper/requirements.txt`, then `python paper/build.py`. The [source](paper/manuscript.md) uses layout directives for computed figures; the build reads the public CSVs and the manuscript.

## Release boundaries
The archive has the saved Glimmer predictions, the 12 episode and bouquet donor networks, the two scope vectors, evaluation prompts, recorded outcomes, and portable code. During packaging we checked the original policy factors and replayed the recorded scores. The public installer and fresh inference path still haven’t been run end to end by someone outside the project. We leave out Qwen weights, background question text, student checkpoints, and the original training pipeline.

If something doesn’t match, open an issue with the command, software versions, expected result, and case IDs. Leave out credentials and local paths.

Copyright © 2026 Ian Greenberg. No general reuse license has been granted. The upstream Qwen model remains subject to its [own terms](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE).
