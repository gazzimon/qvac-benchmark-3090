# QVAC Grid on an RTX 3090

Grid ships for newer cards. These files hold what we changed to run Qwen4-35B-A3B on this one.

| File | What it is |
|---|---|
| [`patches/scheduler-crash.patch`](patches/scheduler-crash.patch) | one extra condition for a crash with several conversations. It is small and does not depend on this card |
| [`patches/qwen4-35b-a3b-sm86.patch`](patches/qwen4-35b-a3b-sm86.patch) | everything we ran, including the line above. Apply only this one to build |
| [`build.sh`](build.sh) | clones Grid at commit 8189666, applies the patch and builds it |
| [`prepare_model.py`](prepare_model.py) | makes a copy of the weights with the `config.json` Grid expects |
| [`compose.yml`](compose.yml) | the options we measured |

## What the patch does

- **Port to `sm86`:** a kernel package for this card, INT4 experts through the Marlin kernels, and the shapes of Qwen4-35B-A3B.
- **Hyper-connections at width 2,048:** Grid already had the combined kernels, but only for 2,560. One conversation went
  from 85 to 104 tokens/s.
- **The crash:** the server stopped with `placed device-input decode could not launch`. A finished conversation stayed in
  the next batch, which then had four rows and three inputs. Without the fix the crash came back after 20 seconds of load.
  With it, three 10-minute loads had no errors.
- **Word embeddings in RAM**, to leave more of the card for the context.

## Four conversations, tokens/s in total

| 4-minute load | Prefixes on the card only | Also in RAM |
|---|---|---|
| Pool of 20,000 tokens | 243 | 160 |
| Pool of 30,600 tokens | 239 | 298 |

The recipe uses the last one: 296 in the 10-minute load.

## Before you rely on it

- We applied the patch to a clean copy of commit 8189666 and it matches the tree we built. We have not run `build.sh` from start to end.
- Quality is from before the last two options. Long prompts and photos are not tested.
- With `tool_choice: none`, Grid leaves the tools out of the prompt. To send the same prompt to every engine, we used
  `auto` and banned the tool-call token.

QVAC Grid is Apache-2.0, and so are these changes.
