# Qwen4-35B-A3B on one RTX 3090: five engines, measured

We ran the chat model of a car-diagnostics assistant in QVAC Fabric, QVAC Grid, QEngine, vLLM and SGLang, on the same card and with the same questions. This report shows where each engine stands, and what we found while trying to make Fabric and Grid faster. Measured on 28 and 29 December 2026.

## Results in one page

- **QEngine is ahead with this model.** It writes 233–243 tokens per second in one conversation, against 112–113 in Fabric, 101 in vLLM and 73–75 in SGLang.
- **QVAC Grid runs on this card, after a port and two fixes.** Grid does not support the RTX 3090 out of the box. With our changes it writes 104 tokens per second in one conversation and 296 in total with four, against 262 in vLLM and 207 in Fabric. Its answers were longer in that test, so it finished fewer requests than either.
- **Fabric is second in one conversation, and needs the least from the computer.** It ran without code changes, with the whole model on the card, photos included. Grid, vLLM and SGLang needed code changes and ran without vision.
- **With reasoning on, the measured quality gap is small.** Fabric answered 212 of 225 correctly and QEngine 219. Our data does not settle whether that difference is real.
- **With reasoning off, Fabric gets fewer answers right.** Three runs gave 596 of 675 (88.3 %), against 431 of 450 (95.8 %) in QEngine.
- **Fabric is slowest at reading long new prompts among the three engines that ran them.** A prompt of 50,000 tokens takes 14.2 s to the first word, against 8.5 s in vLLM and 5.0 s in QEngine.
- **One option makes Fabric read 39 % faster.** Raising the physical batch from 512 to 2,048 tokens (`-ub 2048`) took a 16,384-token prompt from 4.23 to 3.04 s.

| | QEngine | QEngine, 4 GB archive | QVAC Fabric | QVAC Grid | vLLM | SGLang |
|---|---|---|---|---|---|---|
| Correct without reasoning, of 225 | 217 | 214 | 193 | 207 | 201 | 206 |
| Correct with reasoning, of 225 | 219 | 216 | 212 | 209 | 211 | 213 |
| One conversation, tokens/s | 233–243 | 247–250 | 112–113 | 104 | 101 | 73–75 |
| Four for 10 minutes, tokens/s in total | 208 | 521 | 207 | 296 | 262 | 226 |
| Requests finished in those 10 minutes | 372 | 1,131 | 531 | 463 | 674 | 401 |
| Average answer in that load, tokens | 335 | 276 | 234 | 383 | 234 | 338 |
| First word, new prompt | 0.88 s | 1.04 s | 2.74 s | 1.76 s | 1.58 s | 5.72 s |
| First word, repeated prompt | 0.83 s | 0.09–0.14 s | 0.17 s | 0.09–0.14 s | 0.18 s | 0.24 s |
| Card power in the 10 minutes | 371 W | 355 W | 328 W | 371 W | 373 W | 340 W |
| Photos | yes | yes | yes | off | off | off |

A range is the lowest and highest of two passes. The Fabric column uses its default batch of 512 tokens. The Grid column uses our modified build. Its load and new-prompt rows also use two options we added last; its quality was measured before adding them. Answers had no fixed length in the 10-minute load, so read its tokens per second together with the requests. Grid, vLLM and SGLang ran without vision, so they always miss the one question with a photo, which counts for 3 of the 225.

![Speed by engine. Longer is better in the first two panels, shorter in the third. The new prompt has about 9,500 tokens and nothing in the cache.](fig-speed.svg)

## What we compared

Each engine reads its own file format, so nobody can load the same file in all five. **We compare an engine together with its weights, not the engine alone.** Only Grid, vLLM and SGLang share the same weights.

| | QEngine 1.7.3 | QVAC Fabric b9257 | QVAC Grid 8189666 | vLLM 0.31.0 | SGLang 1.0.1 |
|---|---|---|---|---|---|
| Weights | INT4 + INT8, 45.9 GB | UD-IQ4_XS, 32.0 GB | same as vLLM | W4A16 + FP8 table, 45.6 GB | same as vLLM |
| Experts | INT4 | IQ4_XS and Q4_K | INT4 | INT4 | INT4 |
| Other layers | INT8 | mostly Q8_0 to Q5_K | BF16 | BF16 | BF16 |
| N-gram table, in RAM | INT8, 20.8 GB | IQ4_NL, 11.5 GB | FP8, 19 GB | FP8, 19 GB | FP8, 19 GB |
| Context pool, tokens | 262,144 | 98,304 | 30,600 | 82,830 | 20,000 |
| Drafts | DFlash2 | none | none | none | none |
| Code changes | none | none | port to this card, two fixes | two patches | one patch, own FlashAttention build |

The model and the weights from Unsloth and AutoRound are Apache-2.0. QEngine and Fabric are MIT; Grid, vLLM and SGLang are Apache-2.0. The card of the QEngine weights does not state a license.

## Quality

![Difference against QEngine in percentage points, and correct answers of 225. The line is the 95% interval. The hollow dot is Fabric with a larger batch, a second run of the same weights.](fig-quality.svg)

With reasoning, Fabric is −3.1 [−6.7, +0.4] points from QEngine. With the larger batch it is −4.9 [−8.9, −1.8], so a small real loss is possible.

Without reasoning the gap is clearer. We ran the same Fabric weights three times, once with a larger batch, and got 193, 198 and 205 correct answers. Together they are −7.5 [−12.1, −3.3] points from QEngine. **A difference of about ten answers can therefore appear between two runs of the same weights**, and the batch size is not a proven cause of the better score.

Grid is −4.4 [−9.8, +0.0] points from QEngine without reasoning and −4.4 [−8.9, −0.9] with it. The missing photo accounts for 1.3 of those points. With reasoning, the interval stays below zero even without the photo question, so a small real loss is likely.

We do not know if the gap comes from the quantization or from the engine. Two larger versions did not close it: Q4_K_M gave 198 of 225 in an earlier run on another card, and the original BF16 output layer gave 200.

## Speed

### Long conversations

![Time to the first word by prompt length, one request with an empty cache. SGLang has one point because its pool on this card held only 20,000 tokens. Grid is not shown: we did not test it with long prompts.](fig-long.svg)

### Several conversations at once

With four conversations that repeat a known prompt, Fabric writes 221–228 tokens per second in total. If each one brings a new system prompt, it falls to 82–85, against 242–245 in Grid, 228–232 in vLLM and 168–208 in QEngine. Reading is what slows Fabric down, not writing.

In the 10-minute load, Fabric matched QEngine without its archive in tokens per second, and drew 328 W against 371. QEngine wrote longer answers, so requests per minute are not comparable.

### The conversation archive in QEngine

QEngine can keep past conversations in RAM. With 4 GB for this, the same load went from 208 to 521 tokens per second, 2.5 times as many. Any engine compared with QEngine should be tested with this option both on and off.

## Making QVAC Fabric faster

### Larger blocks when reading

Fabric reads a prompt in blocks of 512 tokens by default. Larger blocks help from about 1,000 new tokens on, and change nothing in short messages.

![Reading speed in Fabric by block size, with a 49,152-token context.](fig-block.svg)

| Block | 2,048 new tokens | 8,192 | 16,384 | VRAM |
|---|---|---|---|---|
| 512 (default) | 0.59 s | 2.12 s | 4.23 s | 21,316 MiB |
| 1,024 | 0.51 s | 1.77 s | 3.50 s | 21,438 MiB |
| 2,048 | 0.43 s | 1.54 s | 3.04 s | 21,886 MiB |
| 4,096 | 0.43 s | 1.43 s | 2.82 s | 22,786 MiB |

**We recommend 2,048 for this model on a 24 GB card.** Going to 4,096 adds another 8 % and takes 900 MiB more. Writing speed stays the same.

### Where the time goes

![Share of the time on the card by part of the model, in Fabric. Approximate: we made the card finish each part before starting the next.](fig-stages.svg)

Qwen4 keeps four parallel streams between layers, the hyper-connections. They take 32 % of the time when writing and 23 % when reading, which makes them the largest single part when writing. **We would look there first**, for example with one combined kernel instead of several small steps.

### Drafts

A draft model proposes the next tokens and the main model checks them. In QEngine it is part of the recipe. In Fabric it helped little.

![Fabric with and without drafts, in our modified build. Darker blue: with the changed drafter input.](fig-drafts.svg)

Fabric gives the DFlash2 drafter the mean of the four streams. llama.cpp later changed this to the output of the next layer's mixer, in commit `6d44fea7e`. With that change in our build, accepted drafts rose from 23 % to 33–34 %. The best case, two drafts, reached 117 tokens per second in one conversation against 107 without drafts. With four conversations, no draft setting was faster than none. These are short tests, one or two passes each.

### Smaller findings

- **Choose the next token on the card.** `--backend-sampling` gave 113 tokens per second against 107, and 224 against 208–212 with four conversations.
- **Keep the n-gram table in RAM.** With `--lazy-mode off`, four conversations ran about 10 % faster than when Fabric read the table from disk. It needs 11 GB more RAM.
- **The converter fails with DFlash2.** `convert_hf_to_gguf.py` stops with `TypeError: super(type, obj)` for this drafter. We had to fix it to run the test.

## Making QVAC Grid faster

Grid ships for newer cards. We built it for the RTX 3090 (`sm86`) from commit 8189666, with INT4 experts through Marlin kernels and an integer path for the FP8 table. That version worked, but it was slow, and it crashed with four conversations. Two code fixes and two options changed that.

| Four conversations, tokens/s in total | Known prompt, answers up to 400 tokens | 10-minute load |
|---|---|---|
| After the two fixes | 246 | 230 |
| With prefixes kept in RAM and 30,600 tokens | 295 (RAM only) | **296** |
| vLLM, for comparison | 255–274 | 262 |
| Fabric, for comparison | 221–228 | 207 |

### Two code fixes

- **Hyper-connections at width 2,048.** Grid has a combined kernel for this step, but only for models of width 2,560. Qwen4-35B-A3B is 2,048 wide and fell back to 80 generic multiplications per step. Building the same kernels for 2,048 cut the time on the card from 18.1 to 10.2 ms per step with two conversations. One conversation went from 85 to 104 tokens per second.
- **A crash with four conversations.** Under load, the server stopped with `placed device-input decode could not launch`. A finished conversation stayed in the next batch, which then had four rows and only three inputs. One extra condition in `scheduler_loop.cpp` removes it. **This looks like a scheduler bug, not a problem of our card.** After the fix, three 10-minute loads ran without errors.

### Two options

`--enable-hicache --hicache-size 4` keeps prompt prefixes in RAM when they leave the card. `--max-total-tokens 30600` uses all the memory Grid had found for its pool; we had set it to 20,000. **They only help the load together:**

| 4-minute load, tokens/s in total | Prefixes on the card only | Also in RAM |
|---|---|---|
| 20,000 tokens | 243 | 160 |
| 30,600 tokens | 239 | **298** |

With 20,000 tokens, four long conversations do not fit at once and requests wait in line. We did not find out why the copy in RAM makes that worse. Keeping prefixes in RAM also cut the longest wait for a first word, with four conversations on a known prompt, from 5.8 to 0.3 s.

**Read the load with care.** Grid wrote more tokens per second than vLLM but finished fewer requests, 463 against 674, because its answers were longer: 383 tokens on average against 234. We did not fix the answer length, so this does not show that Grid serves more people.

### What limits one conversation

Grid still trails Fabric here, 104 against 112–113. The experts are INT4, but attention, recurrent layers and output are BF16. We estimate that INT8 for those layers would give 122 to 128 tokens per second and free about 2.2 GB. **That is a projection from our profile, not a measurement.** It needs new kernels, so we would like to know if it interests you before starting.

## A reference: how fast this card can go

[llamAmpere](https://github.com/JakeATX/llamAmpere) is an MIT-licensed fork of llama.cpp with its own kernels for the RTX 3090. We ran version 0.9.5.1 on the same card, without unlocking it, to see how much speed is left. It is not one of the five engines compared here: it uses its own weights (4.6 bits per weight), and **we did not measure its quality**.

| | llamAmpere | Fabric |
|---|---|---|
| Short prompts, one conversation, tokens/s | 242 | 155 (with MTP drafts) |
| Our application's prompt, one conversation, tokens/s | 234 | 112–113 (no drafts) |
| Our application's prompt, four conversations, tokens/s in total | 188 | 221–228 |
| 10-minute load, tokens/s in total | 151 | 207 |

**It is far ahead with one conversation and, with four CPU cores, behind Fabric with four conversations.** The processor holds it back there: in a 3-minute load with its table in RAM it wrote 154 tokens per second with four cores and 202 with eight. We did not run Fabric with eight. With short prompts, the lead has two parts of similar size. It gains 2.9 tokens per step against 2.3 in Fabric, and each step takes 11.2 ms against 14.9. We did not separate the effect of its weights from that of its kernels.

Fabric shares its llama.cpp base, so cheaper and deeper drafts look like a realistic way to make one conversation faster. The short prompts come from [cpuchip/qwen4-3090](https://github.com/cpuchip/qwen4-3090); Fabric ran them with two MTP drafts, `--lazy-mode off` and `--backend-sampling`.

## What would help most in Fabric

1. A larger default block for this model, or a note about `-ub` in its documentation.
2. Faster hyper-connections, the largest part of the writing time.
3. Drafts that cost less per step, with a depth that adapts to how many are accepted.
4. The newer DFlash2 input and the converter fix.

## What would help most in Grid

1. The scheduler fix for finished conversations.
2. The combined hyper-connection kernels for width 2,048.
3. A build for `sm86` cards.
4. INT8 for the dense layers.

## How we measured

- **Machine:** one RTX 3090 with 24 GB at 380 W, used only for the test. Four CPU cores per engine. After a temperature stop, Fabric finished one stretch with two cores, so we repeated its speed, load and long-prompt tests with four. The new-prompt wait is the one figure we did not repeat.
- **Quality:** 75 handwritten questions about cars, in Spanish, English, Portuguese and Chinese, three rounds each. The model has to choose tools and answer. Fixed rules score the result, with no other model as judge.
- **Same requests:** the same prompt, tool order and sampling values for every engine. Without reasoning, `presence_penalty` is 1.5, as the model card recommends.
- **Intervals:** 95 %, from 10,000 resamples of the 75 questions. They cover the choice of questions. They do not fully cover the change from one run to another, and are not corrected for several comparisons.
- **Speed:** medians, after a warm-up pass that does not count. Answers were up to 400 tokens.
- **No user data.** The questions belong to our application and are not published, so others can repeat the speed tests but not the quality score.

## Limits

- One card, one machine and two days.
- We tuned QEngine, Fabric and Grid more than vLLM and SGLang, and did not try a prefix copy in RAM in those two. vLLM and SGLang had little free memory on this card and could do better on a larger one.
- We measured the larger block with prompts from 128 to 16,384 tokens and with the quality test. The 10-minute load and the 50,000-token prompt with `-ub 2048` are not measured.
- In Grid, we did not repeat the quality test with the final two options, and did not test prompts above 20,000 tokens or photos. The short test with prefixes in RAM is a single pass.
- llamAmpere was measured once, for speed only.
- With four long prompts of about 13,000 tokens at once, Fabric found the requested number in 3 of 4, in two passes. The misses were on different texts: one answer reached our 300-token limit before giving it, and the other was a refusal.
- We left out three groups of runs: the first Fabric speed tests, which had no warm-up; quality runs that our temperature guard stopped; and the first runs of every engine, on another card at 290 W, except the Q4_K_M result.

## Reproduce

The recipes for the five engines and llamAmpere, with exact versions, options and patches, are in [qvac-benchmark-3090](https://github.com/gazzimon/qvac-benchmark-3090). The scheduler fix for Grid is also there as [a separate patch](https://github.com/gazzimon/qvac-benchmark-3090/tree/main/models/qwen4-35b-a3b/qvac-grid).
