# We Trained an AI to Rewire Other AIs

**[Read the paper](paper/atlas.pdf)** · [Replay the editor](analysis/editor.py) · [Inspect the data](data/STUDIES.md) · [Try the Qwen compiler](method/README.md) · [Cite](CITATION.cff)

Ian Greenberg · Atlas research note · December 2026 · Preprint v3

We gave a language model a sentence. It gave us eight numbers. Those numbers set the weights of a tiny neural network, and then we switched the language model off. The little network still had to get every possible input right. One wrong answer counted as a failure.

[![Glimmer wrote 64 of 64 working classifiers with feature hints and 60 of 64 without. Each rule had to pass all 256 inputs. A direct formula got all 64.](paper/preview.png)](paper/atlas.pdf)

## Why did it give “loud” a negative weight?

Here’s the first request from our development set: “Return yes when at least two conditions hold among loud, soft, not dark.”

Take the word “loud” above. It pushes the answer toward yes, so why does the editor write a negative weight for it? Because the network we’re writing into stores that feature backwards: its second wire carries the negative of loud. Writing another minus sign cancels it.

Each receiving layout can shuffle and flip its wires. We hand the editor that layout, and its job is to work out which signals matter, which to ignore, and which signs to flip. After that, a small program fills in the weights. Once it’s saved, the network opens and runs on its own; the language model doesn’t need to be there.

For an input z on a signed wire, we put w on ReLU(z) and −w on ReLU(−z), so together they contribute wz. We threshold the sum at zero. The editor picks the signs. Our code supplies the architecture, the input dictionary, and the rule that turns eight numbers into sixteen weights.

We tested 64 rules built from combinations of features that were held out of training. When a helper matched each feature to its mention in the request, the editor produced 64 working classifiers. A second adapter got 64 with those hints and 60 without them. Give it a donor network’s weights instead of an English sentence, and the same adapter transferred 52 rules without hints. A rule only counted if all 256 possible inputs passed. A simple formula also got all 64.

Run `python analysis/editor.py` to see the saved predictions; the exact inputs and controls are in [data/STUDIES.md](data/STUDIES.md).

In English, the helper marks each wire’s feature as mentioned positively, mentioned with a negation, or missing. For transfer, it finds the matching source column. The hints do most of the work. Without them you can still see the feature names, the column signs, and the order you asked for. We replayed the saved predictions; these are development results on a small finite problem.

## What if the model we want to edit is an LLM?

Now the task changes. The rest of the studies use specialized compilers with known input formats. Glimmer didn’t edit Qwen. In our first test we built two networks that agree on every example available for teaching, then asked whether the compiler could keep the difference between them.

Take 24 products and 24 cities, numbered 0 to 23. Put each index in one of three groups based on its remainder mod three, and show the teacher every pairing between different groups. That leaves 192 same-group pairings to test on.

Both sources get exactly the same input vectors. On each side, the vector goes through two rectified features. Let’s call the product and city features a and b, and let u and v be the second pair that say whether a product or city is in group 2. On binary inputs the score is 7ab − 3.5 + 16suv, where s is −1 for one network and +1 for the other. A positive score picks A; otherwise the answer is B. The u and v terms only switch on inside the 8 by 8 block, which is why the networks agree everywhere else. We checked the saved floating-point scores for all 384 allowed inputs and they matched bit for bit.

Our compiler handles the two branches separately, using each branch’s own 24-entry input dictionary. It puts the output coefficients inside the left branch and turns the intercept into a constant. A QR decomposition and then a small SVD give us paired factors for both branches. The two gates sit opposite each other and rely on SiLU(t) − SiLU(−t) = t; multiplying them with the other branch gives the interaction. A map we calibrated earlier places the result into 51 units of the last feed-forward block, where we overwrite the matching rows of the gate and up projections and the matching columns of the down projection.

The score-only control was fitted to all 384 numbers with matrix completion, then sent through the same writer. Both twins ended up with identical transcripts, identical fitted patches, and identical predictions. That has to happen: the procedure is deterministic and sees nothing except the transcript and the same side information for each source. So the control is really about where the information stops. A random procedure could guess well by chance. One score from a region where the twins differ would settle the ambiguity between these two candidates.

For each test shipment, we run a copy of Qwen for each twin and look at the highest-scoring next token over the whole vocabulary. A shipment counts only when both copies match their own source on every wording in that column. For a shifted control, we rotate the product mapping by one slot before writing the patch.

On cotton bound for Boston, the source scores round to −19.5 and +12.5. The score student picked B for both, so one of its answers was right. Its paired score is zero because it lost the difference between the sources, while the direct writer kept it. Across the direct edits, two control tokens changed, so it failed our requirement that all 208 stay put. Restoring the original weights gave every recorded stock token back.

The twins were a made-up diagnostic, on purpose. Our main shipment experiment used four networks trained independently, each with 192 held-out shipments. Because we scored each network on its own, the denominator here is 768 source-by-shipment combinations. For product terms the compiler used separate factors, and for nonlinear functions of sums it used a cosine expansion. All of this used Qwen3.5-4B.

To see a shipment through both sources, run `python analysis/dispatch.py cotton Boston` and `python analysis/dispatch.py cotton Paris`. The first gives scores of −19.5 and +12.5; the second shows a shipment both sources saw the same way. Each call checks all 1,152 recorded source margins against the explicit rules, and the demo needs only Python.

Try the installer guide in [method/README.md](method/README.md) to compile a small classifier into Qwen3 with our episode and bouquet example. We also release the source rules and recorded predictions for the 51-neuron experiment so you can audit them. The shipping compiler and its calibration stay out of this release.

## How far does it go?

The direct writer gained 21 cases over teaching on the five familiar forms, and 42 once all seven were required. It also changed 24 of 416 control tokens. With all seven forms the score dropped to 553/768. That gap between five and seven forms made us wonder what happens when the same decision is asked in more casual language.

Take two image-selection rules and two print-job rules. For each rule we fit three classifiers. Each fit goes into its own widened model with two extra blocks and a token-count trigger. For 208 inputs per fit, we write two requests that keep the same tag order and separators. Four templates are supported and four are informal; they cover the same cases.

On supported prompts, every reply was the right Yes or No with the end token after it. None of the 2,496 informal replies had that exact shape. Still, 828 started with a Yes or No. We stop at two tokens, so that’s as far as we can judge; some of the image questions also read oddly.

Here’s a sharper check. Pick each of the 416 inputs and compare the two-token reply across the six networks installed for that domain. The two rules want opposite answers on 208 of them, and the supported replies followed the rules every time. With informal wording, all six networks gave the same two-token prefix on all 416 inputs. The first two tokens said nothing about which rule was installed.

The noun trigger returned the right label on 416 of 416 decision requests. On 415 paired requests about something else, it returned the same label and stopped. We kept the calculation fixed and changed only the trigger.

The learned trigger gets 399 decisions right and preserves 308 original replies. The two successes land on the same case for 293 of the 416 pairs (70.4%). Another 106 pass the decision test but lose the original reply, 15 preserve the reply and miss the decision, and two fail both. The 17 decision misses are 15 malformed continuations and two wrong labels. On the other request the first token stays fixed in 330 cases, so checking only that token would miss 22 changes.

What if the classifier was trained by someone else? We took the public MediaPipe AverageWord sentiment model and transferred its decision into a widened Qwen3-0.6B. Across 3,000 reviews, Qwen reproduced 95.6% of its decisions. Of the 806 mistakes the original classifier made, 722 survived the move.

The wording prompts are in [data/wording_prompts.csv](data/wording_prompts.csv), and the review counts are in [data/sentiment.csv](data/sentiment.csv). These four studies use different edits, prompts, and scoring rules. We chose them retrospectively from Atlas development work. They test restricted classifier transfer, not an automatic reader and writer for arbitrary skills.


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

Saved Glimmer predictions, check scripts, and review totals are online. The compiler and donor networks for episode and bouquet are online as well, along with the two scope vectors, evaluation prompts, recorded outcomes, and portable code. During packaging we checked the original policy factors and replayed the recorded scores. The public installer and fresh inference path still haven’t been run end to end by someone outside the project. We left out Qwen weights, background question text, student checkpoints, and the original training pipeline. Fresh outputs were not regenerated.

If something doesn’t match, open an issue with the command, software versions, expected result, and case IDs. Leave out credentials and local paths.

Copyright © 2026 Ian Greenberg. No general reuse license has been granted. The upstream Qwen model remains subject to its [own terms](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE).

Ian Greenberg directed the project. AI assistants helped with implementation, testing, analysis, and writing. This research note hasn’t been peer reviewed.

Comments and corrections are welcome.

The paper gives the full setup, limits, and citations. The saved outputs and checks described here let you rerun every number yourself, and the repository issue tracker is the best place for corrections or follow-up questions.