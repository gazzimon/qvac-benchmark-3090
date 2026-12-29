# QVAC Fabric: lab notes for Qwen4-35B-A3B

What we tried to make Fabric faster and more accurate with this model, in order, including what did not work.
Fabric b9257, one RTX 3090. "tok/s with 4" is the total for 4 conversations with prompts already in the cache.

## Current state

| Change | Kind | Effect | Kept |
|---|---|---|---|
| KV cache in Q8_0, `-fitt 300` | option | everything fits on the card, photos included: 22,624 MiB | yes |
| `--backend-sampling` | option | 200 → 220 tok/s with 4 | yes |
| MTP drafts | option | 202 → 162 tok/s with 4; 121 → 155 with 1 and short prompts, see section 12 | no |
| DFlash2 drafts | converter fix | 202 → 142 tok/s with 4 | no |
| `-b 2048 -ub 2048` | option | 39 % faster reading of a 16,384-token prompt | yes |
| `--lazy-mode off` | option | 213 → 233 tok/s with 4, no disk reads | yes |
| Original BF16 output layer | file | 198 → 200 correct of 225, within noise | no |
| `presence_penalty` 1.5 without thinking | request | 199 → 198 correct of 225, within noise | same value for all engines |
| Two-stage output layer | engine code | not written, see section 7 | no |

## 1. Everything on the card (28 December 2026)

By default the vision projector and a 16-bit KV cache left part of the experts outside the card. With
`-mmdev none -fa on -ctk q8_0 -ctv q8_0` all layers and experts fit, with 98,304 tokens of context.

Correction: `-mmdev none` made photos run on the CPU and overheated it, see section 7. Without it, and with `-fitt 300`,
the projector fits on the card too: 22,624 MiB in total, no experts in RAM, and the photo question took 4.3 s.

Quality and long prompts were measured later, up to 50,000 tokens, without a crash. llama.cpp issue #33871 reports a crash with
this model near 18,000 tokens when flash attention is on.

## 2. Our first speed tests were wrong (28 December 2026)

They measured the first pass after loading, when the server reads four prompts of 9,100 tokens. The same server gave
67 tok/s in that pass and 199 in the next one. Every test since then has a warm-up pass that does not count. The
results below replace the earlier ones.

## 3. Drafts (28 December 2026)

RTX 3090 at 380 W, two passes after the warm-up:

| Variant | tok/s with 4 | Drafts accepted |
|---|---|---|
| no drafter | 201, 203 | |
| MTP, 1 draft | 157, 89 | 65 % |
| MTP, 2 drafts | 165, 159 | 50 % |
| DFlash2, 3 drafts | 142, 142 | 23 % |

MTP loses speed even when 65 % of its drafts are right, so checking several tokens at once looks expensive in Fabric
for this model. Section 10 has the time of each part, without drafts.

DFlash2 also accepts few drafts. Fabric gives the drafter the mean of the four hyper-connection streams
(`src/models/qwen4exp.cpp`), while SGLang gives it the output of the next layer's mixer. llama.cpp changed this in
commit `6d44fea7e`. We tested the idea later: section 11.

To convert DFlash2 we had to fix `convert_hf_to_gguf.py`, which stops with `TypeError: super(type, obj)` for this model.

## 4. Power limit (28 December 2026)

290 W: 183 and 185 tok/s with 4. 380 W: 199, one pass. The card drew at most 321 W in that pass.

## 5. Pick the next token on the card (28 December 2026)

The server sent the scores of all 248,320 tokens to the CPU for every new token, and used most of one CPU core.
`--backend-sampling` makes the choice on the card. No code changes.

| | tok/s with 4 | tok/s, 1 conversation |
|---|---|---|
| CPU picks | 194, 203, 204 | 103 |
| card picks | 212, 223, 224 | 109 |

All the final quality runs use it.

## 6. Sudden drops to half speed (28 December 2026)

One pass gave 87 tok/s instead of 191 with the same settings. The card was almost idle for 80 % of that pass, and
nothing was hot. Fabric reads tables larger than 4 GB from disk on demand (`--lazy-mode auto`), and this model's
n-gram table takes 11.5 GB. Our SSD sometimes drops to 2-10 MB/s. We suspect the disk, but have not confirmed it.
`--lazy-mode off` keeps the table in RAM. `--mlock` does not exist in this version.

Both modes, each started after removing the files from memory, with `--backend-sampling`. The first pass is left out:

| | tok/s with 4 | Read from the SSD per pass | Container memory at start |
|---|---|---|---|
| on demand (default), first start | 209, 208, 217 | 145 to 182 MB | 20.4 GB |
| `--lazy-mode off` | 236, 236, 228 | 0 MB | 31.2 GB |
| on demand (default), second start | 207, 215, 217 | 153 to 189 MB | 20.4 GB |

Keeping the table in RAM was about 10 % faster and costs 11 GB of RAM. The sudden drop did not happen in any of these
passes, so this does not prove that the disk caused it.

## 7. The output layer in two stages

QEngine picks 16 candidates with a small INT4 copy of the output layer, then scores those 16 again with the original
weights. Fabric uses one Q6_K layer (0.417 GB) for everything.

- **Memory:** a two-stage layer would save about 0.16 GB. In QEngine it saves more, because the full layer takes 1 GB.
- **Speed:** reading the Q6_K layer takes about 0.5 ms of a 16 ms step, so we estimate a gain of 1 to 2 %.
- **Quality:** unknown. The exact second stage could recover answers lost to Q6_K.

So we test quality first, without touching the engine. [`swap_output_head.py`](tools/swap_output_head.py) writes a copy
of the GGUF where only the output layer changes, from Q6_K to the original BF16, and checks that every other tensor is
identical.

```
python3 tools/swap_output_head.py extract model-00032-of-00033.safetensors head.bf16
PYTHONPATH=qvac-fabric/gguf-py python3 tools/swap_output_head.py swap \
  Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf head.bf16 Qwen4-35B-A3B-UD-IQ4_XS-headBF16-00001-of-00002.gguf
ln Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf Qwen4-35B-A3B-UD-IQ4_XS-headBF16-00002-of-00002.gguf
```

We ran 3 rounds of 75 questions without thinking for each file, alternating the two. If BF16 is not better, there is no
reason to write the two-stage code.


### A failed run (28 December 2026)

Our first run is not valid. Section 1 put the vision projector in RAM, so Fabric processed the only question with a
photo on the CPU. That took the CPU to 90-92 °C, and our temperature guard stopped the server in every round, near
question 38 of 75. All later questions failed because the server was gone, not because of the answers. We repeated the run
with the projector on the card, where the Q8_0 cache leaves room.

### Result

| Fabric, without thinking | Correct by round (of 75) | Total of 225 |
|---|---|---|
| Q6_K output layer, no penalty | 65, 67, 67 | 199 |
| Q6_K output layer, `presence_penalty` 1.5 | 68, 63, 67 | 198 |
| BF16 output layer, `presence_penalty` 1.5 | 70, 67, 63 | 200 |
| QEngine, `presence_penalty` 1.5 | 74, 70, 73 | 217 |

Differences in points, with 95 % intervals from resampling the questions:

- BF16 against Q6_K output layer: +0.9 [-4.4, +6.7]
- penalty against no penalty: -0.4 [-5.8, +5.3]
- Fabric (Q6_K, penalty) against QEngine: -8.4 [-13.8, -3.6]

**Decision: we did not write the two-stage layer.** The original weights showed no gain in accuracy, and the expected
gain in speed is 1 to 2 %. The test cannot rule out a difference of a few points. The gap with QEngine comes from
somewhere else: the quantization of the other layers, or the engine. We have not separated the two.

## 8. A sampling setting that favoured QEngine (28 December 2026)

For requests without thinking that do not set it, QEngine applies `presence_penalty` 1.5, the value the model card
recommends. Its log says so at start. Our requests did not set it, so the other three engines ran with 0. QEngine led
by 6 to 18 correct answers of 222 without thinking and had no such lead with thinking, where its default is 0. This
setting could have explained part of the gap, so we measured it.

QEngine result, 3 rounds of 75: 217 of 225 with 1.5 and 216 with 0. So the penalty does not explain QEngine's score.
It could still help another engine.

It made no measurable difference in Fabric either (table in section 7). In the final runs every engine receives the
same explicit value.

Fabric can apply this penalty on the card too, so section 5 should still hold. The same run measures the speed with it.

## 9. Larger blocks when reading (28 December 2026)

Fabric reads prompts in blocks of 512 tokens by default. We changed `-b` and `-ub`, with a 49,152-token context:

| Block | 2,048 new tokens | 8,192 | 16,384 | VRAM |
|---|---|---|---|---|
| 512 | 0.59 s | 2.12 s | 4.23 s | 21,316 MiB |
| 1,024 | 0.51 s | 1.77 s | 3.50 s | 21,438 MiB |
| 2,048 | 0.43 s | 1.54 s | 3.04 s | 21,886 MiB |
| 4,096 | 0.43 s | 1.43 s | 2.82 s | 22,786 MiB |

The recipe uses 2,048: 39 % faster than 512 with the longest prompt, and 23,232 MiB with the full 98,304-token context.
Writing speed did not change. Quality with 2,048 was 205 of 225 without reasoning and 208 with it.

The same weights gave 193, 198 and 205 of 225 without reasoning in three runs, so one run can differ from another by
about ten answers. We do not credit the block size for the higher score.

## 10. Where the time goes (28 December 2026)

A lab build waits for the card after each part of the model. The waits change the timing, so these shares are approximate:

| Part | Reading 512 tokens | Writing, 1 conversation |
|---|---|---|
| Experts | 39 % | 21 % |
| Hyper-connections | 23 % | 32 % |
| Recurrent layers | 16 % | 19 % |
| Full attention | 20 % | 23 % |
| Output and n-grams | 3 % | 5 % |

## 11. DFlash2 with the newer input (28 December 2026)

We applied the idea of llama.cpp commit `6d44fea7e` in the lab build: the drafter receives the output of the next layer's
mixer, not the mean of the four streams. Without `--backend-sampling`, one or two short passes each:

| Variant | tok/s, 1 conversation | tok/s with 4 | Drafts accepted |
|---|---|---|---|
| no drafter | 107 | 208–212 |  |
| MTP, 1 draft | 109 | 175 | 65 % |
| DFlash2, 3 drafts, released input | 90–97 | 163–170 | 23 % |
| DFlash2, 3 drafts, newer input | 109–110 | 187–195 | 33–34 % |
| DFlash2, 2 drafts, newer input | 117 | 199 | 44 % |
| DFlash2, 1 draft, newer input | 108 | 187 | 59 % |

Two drafts helped a little with one conversation. With four, no variant beat running without a drafter, so the recipe has none.
The lab build is not published here.

## 12. MTP drafts with short prompts (29 December 2026)

We repeated the test of [cpuchip/qwen4-3090](https://github.com/cpuchip/qwen4-3090): four short prompts, two seeds, one
conversation, up to 1,024 tokens. Medians in tok/s:

| Options | no drafter | MTP, 1 draft | MTP, 2 drafts | DFlash2, 4 drafts |
|---|---|---|---|---|
| defaults | 114 | 130 | 143 |  |
| `--lazy-mode off -t 2 --backend-sampling` | 121 | 140 | **155** | 149 |

For short prompts and one conversation, add
`-md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2`.

With our application's prompt of 9,100 tokens the gain almost disappears: 114 without drafts and 117 to 119 with two.
The recipe serves four conversations, so it still has no drafter.
