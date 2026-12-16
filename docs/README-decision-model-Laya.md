# Laya (decision model, 421M, English)

> **Laya** is an English **decision model**: it answers typed questions (`choice`,
> `score`, yes/no `noul`) about a state with probabilities, in one forward pass, without
> generating text. Base model ModernBERT-large (30 layers x 1024), Apache 2.0, source
> [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya), GGUF
> [ggml-org/Laya-GGUF](https://huggingface.co/ggml-org/Laya-GGUF).
>
> Read [README-decision-models.md](README-decision-models.md) first: what decision
> models are, the `run_decision` interface, and how a request is answered.
>
> It runs on the **same `llama_cpp` canister** as the chat models. Follow the main
> [README.md](../README.md) for `# Set up`, then use the steps here.

## Headline results (local replica, llama_cpp_canister with llama.cpp b11476)

| Measure                        | Value                                                        |
|--------------------------------|--------------------------------------------------------------|
| gguf                           | Laya-Q8_0.gguf, 449,397,600 bytes                            |
| heap after `load_model`        | 686 MB (`wasm_heap_bytes = 686_227_456`)                     |
| instructions per token         | ~1.05 B (about 7x Julia-1)                                   |
| max tokens per question        | ~390, over several calls above ~33; a longer one is an `Err` |
| one 29-token question          | ~34.5 B cycles on the local replica                          |
| `max_tokens_update`            | 0: each call stops itself before the IC's limit              |
| accuracy vs llama-server (CPU) | within 0.011 on every probability                            |

Laya is numerically stable: llama-server reproduces the PR #29818 reference table to
0.004, and the canister matches llama-server to 0.011.

## Prompts must be compact

Each question is one forward pass over question + options + state. One update call fits
33 tokens; a longer question runs in windows of encoder layers over several calls, with the
same answer, at ~1.05 B instructions per token, up to ~390 tokens. Laya's template spends
tokens on structure, so tight questions keep the cost down:

| Question                                                                                           | Tokens |
|----------------------------------------------------------------------------------------------------|--------|
| `choice` "Intent?" refund/cancel/track/other, state "Charged twice for order 4471, refund please!" | 29     |
| `noul` "Urgent?" (true: "urgent", false: "can wait"), same state                                   | 32     |
| `score` "Mood?" calm/angry, same state                                                             | 31     |
| `score` "Mood?" calm/annoyed/angry, same state                                                     | > 33   |

- Score levels render as `level 0: calm`: about 4 tokens per level.
- A `noul` without descriptions renders as "no, the statement does not hold" / "yes, the
  statement holds": give short descriptions instead.
- Keep the state to the essential sentence. For longer states, use
  [Kev-0.8B](README-decision-model-kev-0.8b.md): it stores the state over several calls.

## Get the gguf

```bash
mkdir -p models/ggml-org/Laya-GGUF
```

```bash
wget -c -O models/ggml-org/Laya-GGUF/Laya-Q8_0.gguf https://huggingface.co/ggml-org/Laya-GGUF/resolve/main/Laya-Q8_0.gguf
```

Verify the sha256:

```bash
shasum -a 256 models/ggml-org/Laya-GGUF/Laya-Q8_0.gguf
# -> c06528c5746d3bb8baa72a27938be95abbfd0b226f8471e8a9e365ed0bb066d2
```

## Upload the gguf

```bash
python -m scripts.upload --network local --canister llama_cpp --canister-filename models/model.gguf models/ggml-org/Laya-GGUF/Laya-Q8_0.gguf
```

## Load the model

```bash
icp canister call llama_cpp load_model '(record { args = vec {"--model"; "models/model.gguf"; "--no-warmup"; "-c"; "2048"; "-b"; "2048"; "-ub"; "2048"} })' -e local
# -> Ok = record { output = "Model succesfully loaded into memory."; ... }
```

## Set the per-call token budget

```bash
icp canister call llama_cpp set_max_tokens '(record { max_tokens_query = 0 : nat64; max_tokens_update = 0 : nat64 })' -e local
```

`0` means no cap: each message runs what fits, and stops before the IC's instruction
limit. A question that does not fit runs in windows of encoder layers (Laya has 28) over
several messages, keeping the hidden state between them (see
[README-decision-models.md](README-decision-models.md#long-questions-windows-of-encoder-layers)).
The answer is the same as from one pass.

`run_decision_full` answers a whole request in one call. Measured on a local replica,
right after `load_model` (the first request also measures the cost of the head):

| Request                                       | Tokens | Instructions                  | Time   |
|-----------------------------------------------|--------|-------------------------------|--------|
| 3 compact questions (`test/test_decision.py`) | 92     | 98.7 B                        | 10.1 s |
| the 5 questions of PR #29818                  | 414    | 417.6 B                       | 43.5 s |
| 1 question, the compact state 12x             | 150    | 152.2 B                       | 15.2 s |
| 1 question, the compact state 20x             | 238    | 242.3 B                       | 24.7 s |
| 1 question, the compact state 26x             | 304    | 312.9 B                       | 32.0 s |
| 1 question, the compact state 34x             | 392    | 414.6 B                       | 42.9 s |
| 1 question, the compact state 40x             | 458    | `Err`: its head needs ~39.9 B | 0.3 s  |

The last window of a question runs the decision head over all its tokens, and that has to
fit one message: ~390 tokens. A longer question returns an `Err` that names it, before
any window runs. The state is what makes a question long: the model's template cuts the
question's instructions and options to the model's `max_head_tokens`.

## Ask a question

```bash
icp canister call llama_cpp run_decision_full '(record { state = variant { Text = "Charged twice for order 4471, refund please!" }; questions = vec { record { id = "intent"; kind = variant { choice }; instructions = "Intent?" } }; options = vec { record { question_id = "intent"; key = "refund"; description = "" }; record { question_id = "intent"; key = "cancel"; description = "" }; record { question_id = "intent"; key = "track"; description = "" }; record { question_id = "intent"; key = "other"; description = "" } } })' -e local
```

Verified on-chain output (local replica), and the canister log:

```
answers = vec { record { id = "intent"; kind = variant { choice }; choice = "refund"; confidence = 0.93; ... } };
input_tokens = 29; pending = vec {};

llama_cpp: run_decision - intent (choice, 29 tokens) -> refund (p=0.95, confidence=0.93)
llama_cpp: run_decision - full: step 1, 29 tokens, 0 pending, 34.50 B instructions
```

The three compact questions of `test/test_decision.py`, sent as three one-question
requests to `run_decision_full`, are each answered in one call of ~4 s (29, 32 and 31
tokens, 34.5B to 38.4B instructions):

| Question    | Canister     | llama-server (CPU) |
|-------------|--------------|--------------------|
| intent      | refund 0.951 | refund 0.962       |
| urgent      | p(yes) 0.907 | p(yes) 0.906       |
| frustration | angry 0.9905 | angry 0.9908       |

## What it's good (and not good) for

- **Good:** precise English decisions on very short inputs: a chat line, a command, a
  title, a one-sentence agent output. Best accuracy of the two on-chain decision models.
- **Not good:** anything longer than ~33 tokens per question, including most real
  messages with context. For longer inputs, use [Julia-1.5](README-decision-model-julia-1.5.md)
  (~140 tokens per question in one call) or [Kev-0.8B](README-decision-model-kev-0.8b.md): its state, up
  to ~4,000 tokens, is stored over several calls, while each question (instructions +
  options) must still fit in one call.
