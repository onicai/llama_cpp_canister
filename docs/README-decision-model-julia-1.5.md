# Julia-1.5 (decision model, 144M, multilingual)

> **Julia-1.5** is a small, multilingual **decision model**: it answers typed questions
> (`choice`, `score`, yes/no `noul`) about a state with probabilities, in one forward
> pass, without generating text. Base model mmBERT-small (24 layers x 384), Apache 2.0,
> source [SupersonicLabs/Julia-1.5](https://huggingface.co/SupersonicLabs/Julia-1.5),
> GGUF [onicai/Julia-1.5-GGUF](https://huggingface.co/onicai/Julia-1.5-GGUF), converted by
> onicai.
>
> Read [README-decision-models.md](README-decision-models.md) first: what decision
> models are, the `run_decision` interface, and how a request is answered.
>
> It runs on the **same `llama_cpp` canister** as the chat models. Follow the main
> [README.md](../README.md) for `# Set up` (icp-cli, Python env, build, deploy, cycles),
> then use the steps here.

## Headline results (local replica, llama_cpp_canister v0.25.0rc2)

| Measure                   | Value                                                   |
|---------------------------|---------------------------------------------------------|
| gguf                      | Julia-1.5-f32.gguf, 591,646,112 bytes                   |
| heap after `load_model`   | 744 MB (`wasm_heap_bytes = 744_095_744`)                |
| instructions per token    | ~0.24 B                                                 |
| max tokens per question   | up to 1,024, the original model's context (tested: 994) |
| longest question per call | ~140 tokens: a longer one runs over several messages    |
| one 87-token question     | ~21 B instructions                                      |
| `max_tokens_update`       | 0: each call stops itself before the IC's limit         |

The 5-question request of llama.cpp PR #29818 (396 tokens) is answered by one
`run_decision_full` call, in 5 steps and 96.5 B instructions. The `run_decision` loop
answers it in 5 update calls.

## Why f32

Measured with that same request; "answers changed" counts the questions with another answer
than f32 gives:

| GGUF | Size   | Instructions per token | Heap after `load_model` | Answers changed |
|------|--------|------------------------|-------------------------|-----------------|
| f32  | 592 MB | 0.24 B                 | 744 MB                  | -               |
| f16  | 303 MB | 0.73 B                 | 456 MB                  | 0 of 5          |
| Q8_0 | 168 MB | 0.15 B                 | 321 MB                  | 2 of 5          |

## From Julia-1 to Julia-1.5

Julia-1 still runs in the canister. To switch, upload the Julia-1.5 gguf and load it: the
requests stay the same. What changes is the cost, because Julia-1 was used at Q8_0:
~0.24 B instructions per token (was ~0.15 B), and 592 MB to upload (was 168 MB). Its
probabilities differ too, so check any threshold you use.

## Get the gguf

```bash
mkdir -p models/onicai/Julia-1.5-GGUF
```

```bash
wget -c -O models/onicai/Julia-1.5-GGUF/Julia-1.5-f32.gguf https://huggingface.co/onicai/Julia-1.5-GGUF/resolve/main/Julia-1.5-f32.gguf
```

Verify the sha256:

```bash
shasum -a 256 models/onicai/Julia-1.5-GGUF/Julia-1.5-f32.gguf
# -> 0bcfafd3f5ac1d7d19f7b02cefe6831b3501efa9a112a2020586c19bdd5adec9
```

The gguf files were made with [scripts/convert_julia_1_5.py](../scripts/convert_julia_1_5.py).
It adds the model's calibration temperatures and its head length (512) to the config that
llama.cpp's converter reads, which does not find them in this model otherwise.
Its Python packages are in `scripts/requirements-convert.txt` and need Python 3.12 or newer.

## Upload the gguf

```bash
python -m scripts.upload --network local --canister llama_cpp --canister-filename models/model.gguf models/onicai/Julia-1.5-GGUF/Julia-1.5-f32.gguf
```

## Load the model

The model is a bidirectional encoder: the whole prompt of a question is evaluated in one
batch, so `--batch-size` and `--ubatch-size` must be at least the longest question
(2048 is plenty). No KV cache is allocated. `--no-warmup` as for every model.

```bash
icp canister call llama_cpp load_model '(record { args = vec {"--model"; "models/model.gguf"; "--no-warmup"; "-c"; "2048"; "-b"; "2048"; "-ub"; "2048"} })' -e local
# -> Ok = record { output = "Model succesfully loaded into memory."; ... }
```

`load_model` reads the decision metadata from the gguf (`modern-bert.decision.type =
laya`) and switches the context to embedding mode. On a decision model, `run_update`,
`run_query` and `new_chat` return `Err` ("use run_decision").

## Set the per-call token budget

```bash
icp canister call llama_cpp set_max_tokens '(record { max_tokens_query = 0 : nat64; max_tokens_update = 0 : nat64 })' -e local
```

`0` means no cap: each message answers the questions that fit, and stops before the IC's
instruction limit; the rest is answered in the next step of a `run_decision_full`, or the
next `run_decision` call. With ~0.24 B instructions per token, one message fits a question
of up to ~140 tokens. A longer question runs in windows of encoder layers over several
messages, with the same answer (see
[README-decision-models.md](README-decision-models.md#long-questions-windows-of-encoder-layers)).

## Ask a question

The `intent` question of llama.cpp PR #29818, with the customer data as a JSON state:

```bash
icp canister call llama_cpp run_decision_full '(record { state = variant { Json = "{\"message\": \"Hi, I was charged twice for my order #4471 and I want a refund.\", \"plan\": \"pro\", \"order\": {\"id\": 4471, \"items\": [\"phone case\", \"charger\"]}}" }; questions = vec { record { id = "intent"; kind = variant { choice }; instructions = "What does the customer want?" } }; options = vec { record { question_id = "intent"; key = "refund"; description = "wants money back" }; record { question_id = "intent"; key = "cancel"; description = "wants to cancel an order" }; record { question_id = "intent"; key = "track"; description = "wants to know where an order is" }; record { question_id = "intent"; key = "other"; description = "anything else" } } })' -e local
```

Verified on-chain output (local replica):

```
answers = vec { record { id = "intent"; kind = variant { choice }; choice = "refund"; confidence = 0.98; ... } };
probabilities = vec { refund 0.986; cancel 0.0025; track 0.0022; other 0.0094 };
input_tokens = 87; pending = vec {};
```

and the canister log (`icp canister logs llama_cpp -e local`):

```
llama_cpp: run_decision - intent (choice, 87 tokens) -> refund (p=0.99, confidence=0.98)
llama_cpp: run_decision - 87 tokens this call, 1/1 questions answered
llama_cpp: run_decision - full: step 1, 87 tokens, 0 pending, 21.00 B instructions
```

Several questions about the same state go in one request; each gets its own forward pass
(the state is part of every question's prompt). `run_decision_full` answers all of them
in one call. With `run_decision`, re-send the identical request while `pending` is not
empty: answers of earlier calls are kept in a per-principal file and returned with the
new ones.

## Compared with llama-server

`llama-server` (`POST /v1/systemone`, CPU, same llama.cpp commit) and the canister agree
within 0.001 on every probability of the 5-question request. `test/test_decision.py` checks
this with a tolerance of 0.01. `llama-server` in turn matches the reference logits that ship
with the original model within 0.0001, on the three of its four test rows that fit the
context.

## What it's good (and not good) for

- **Good:** routing and intent detection, moderation (`noul`: "is this spam?"),
  urgency triage, checking an agent's output before it acts, on short inputs. Act on high-confidence answers.
- **Not good:** fine distinctions where the top two options are close. A long input
  works, but every question pays for all of its tokens: for a long state asked many
  questions, [Kev-0.8B](README-decision-model-kev-0.8b.md) stores the state once and
  every question then costs only its own tokens. So does
  [Julia-2](README-decision-model-julia-2.md), with up to 255 options per question and
  questions of any length that fits its context; a token costs ~6x more than here.
- **State format matters.** For the PR's refund message, Julia-1.5 answers `refund` with
  0.99 when the state is the PR's JSON object, but with only 0.49 (`other`: 0.41) when the
  same sentence is sent as plain text. Test your state format.
- For English with higher precision, see [README-decision-model-Laya.md](README-decision-model-Laya.md)
  (much more expensive per token).
