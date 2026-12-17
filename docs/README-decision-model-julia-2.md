# Julia-2 and Julia-2-Flash (decision models, 753M and 666M)

> **Julia-2** is a **decision model**: it answers typed questions (`choice`, `score`, yes/no
> `noul`) about a state with a probability per option, without generating text. Source
> [SupersonicLabs/Julia-2](https://huggingface.co/SupersonicLabs/Julia-2), Apache 2.0, a
> Qwen3.5-0.8B trunk: 1.06B parameters with its vision and audio parts, 753M in the canister's
> gguf. **Julia-2-Flash** is the smaller version, with 20 of the 24 layers.
>
> The canister stores the state once and then asks any number of questions about it, with up
> to **255 options** each. It reads **text**: Julia-2's picture and speech input is not
> supported here.
>
> Read [README-decision-models.md](README-decision-models.md) first: what decision models
> are, and the `run_decision_full` interface.

# From Julia-1.5 to Julia-2

|                                | Julia-1.5 (f32)                             | Julia-2 (Q8_0)                                         |
|--------------------------------|---------------------------------------------|--------------------------------------------------------|
| options per question           | 2-20 (its model card)                       | 2-255                                                  |
| question and options           | 512 tokens together, longer options are cut | no limit of its own: state + question fit `--ctx-size` |
| state                          | within 1,024 tokens, question included      | ~4,000 tokens with `-c 4096` (tested: 1,999)           |
| several questions on one state | every question reads the whole state again  | the state is read and stored once                      |
| a state that grows             | starts over                                 | only the new text is read                              |
| instructions per token         | ~0.24 B                                     | ~1.43 B                                                |
| gguf                           | 592 MB                                      | 812 MB                                                 |
| heap after `load_model`        | 744 MB                                      | 1.22 GB                                                |

## Accuracy against the number of options

300 messages of the CLINC150 test set, each with its true intent and random other intents as
the options, e.g. "What is the user's intent?" with `oil change how`, `freeze account`, ...
(Q8_0 for Julia-2, f32 for Julia-1.5, read with `llama-server`):

| Options | Julia-1.5 | Julia-2 | Julia-2-Flash |
|---------|-----------|---------|---------------|
| 5       | 88.3%     | 99.3%   | 99.3%         |
| 10      | 81.0%     | 99.7%   | 100.0%        |
| 20      | 76.3%     | 98.3%   | 98.3%         |
| 50      | -         | 95.3%   | 95.0%         |
| 100     | -         | 88.7%   | 87.7%         |
| 150     | -         | 83.7%   | 79.0%         |

This is one public data set with one wording of the question; we do not know whether it was in
the training data of these models. Test your own labels:

- **Near 255 options it can fail.** With 240 options like `return shoes` and `track sandals`
  plus 15 others, a message about returning shoes got `track sandals` (0.08). The original
  runtime gave the same answer. A description per option put `return shoes` first, at 0.07.
- **Look at the probability**: it was low in that case. When the labels have two parts, ask two
  questions (which action, which product).

Its makers also list as new over Julia-1.5: option descriptions are read as meaning, numbers
are compared correctly, negated questions work in any phrasing, and the order of the options
matters less ([model card](https://huggingface.co/SupersonicLabs/Julia-2)). We did not
test those claims.

**Julia-1.5 stays the cheaper choice** for a short input with one or two questions: a token
costs ~6x less. Julia-2 is for long or growing states, many questions about one state, and
long lists of options.

# Headline results

Measured on a local replica (the same instruction limits as mainnet), with the load
arguments below. One `run_decision_full` call per row, except where noted:

| Request                                                                     | Tokens | Time  | Instructions |
|-----------------------------------------------------------------------------|--------|-------|--------------|
| store a 169-token ticket and answer 5 questions about it                    | 349    | 62 s  | 500 B        |
| one more yes/no question about the stored ticket                            | 36     | 6 s   | 51.5 B       |
| store an 86-token message, one question with 60 options                     | 345    | 62 s  | 499 B        |
| store a 27-token message, one question with 255 options                     | 1,337  | 259 s | 2,035 B      |
| store a 1,999-token state and answer one question, 115 `run_decision` calls | 2,031  | 397 s | 3,181 B      |
| one more yes/no question about the stored 1,999 tokens                      | 34     | 7 s   | 57 B         |

- **The cost is the number of tokens:** ~1.43 B instructions each, rising to ~1.7 B on a
  2,000-token state, and about as many cycles on the local replica. Every option adds its
  tokens, so a long list is expensive: keep the keys short and leave out descriptions that
  add nothing.
- **icp-cli stops waiting after 5 minutes**, while the canister goes on. For a request of more
  than ~1,300 tokens in all, re-send `run_decision` until `pending` is empty.

## Accuracy of the GGUFs

Against the 300 reference answers that ship with Julia-2 (for Flash: its own PyTorch
runtime on the same questions), read with llama.cpp on a CPU:

| File                                | Size     | Same answer | Largest difference |
|-------------------------------------|----------|-------------|--------------------|
| `Julia-2-canister-Q8_0.gguf`        | 812 MB   | 299 of 300  | 0.034              |
| `Julia-2-Flash-canister-Q8_0.gguf`  | 720 MB   | 299 of 300  | 0.027              |
| `Julia-2-canister-f16.gguf`         | 1,517 MB | 299 of 300  | 0.010              |
| `Julia-2-Flash-canister-f16.gguf`   | 1,345 MB | 300 of 300  | 0.0004             |

Use Q8_0: f16 was not measured in the canister.

# Set up

Follow the main [README.md](../README.md#set-up) up to and including the deploy of the wasm.
The canister needs a `wasm_memory_limit` above the heap: 3.75 GiB leaves headroom.

```bash
icp canister top-up llama_cpp --amount 20000000000000 -e local
```

```bash
icp canister settings update llama_cpp --wasm-memory-limit 4026531840 -e local
```

## Get the gguf

Only the files with `canister` in their name run here; the others in the same repository are
for `llama-server`.

```bash
mkdir -p models/onicai/Julia-2-GGUF
```

```bash
wget -c -O models/onicai/Julia-2-GGUF/Julia-2-canister-Q8_0.gguf https://huggingface.co/onicai/Julia-2-GGUF/resolve/main/Julia-2-canister-Q8_0.gguf
```

```bash
shasum -a 256 models/onicai/Julia-2-GGUF/Julia-2-canister-Q8_0.gguf
# -> c1998d036ab3347ef6879abc226f1e215b16047a3483253b99d3c0d99ce11bf2
```

For Julia-2-Flash: `Julia-2-Flash-canister-Q8_0.gguf` in
[onicai/Julia-2-Flash-GGUF](https://huggingface.co/onicai/Julia-2-Flash-GGUF), sha256
`ae6c1b9e6ca2fbe04fbf5fcd8c5c1094dd2ce3e6a8fa4b7f3ea6266140034756`.

The files were made with [scripts/convert_julia_2.py](../scripts/convert_julia_2.py). To make them
yourself, in a Python environment of its own (3.12 or newer):

```bash
pip install -r scripts/requirements-convert.txt
hf download SupersonicLabs/Julia-2 --local-dir <model_dir>
python scripts/convert_julia_2.py src/llama_cpp_onicai_fork <model_dir> <out_dir> --name Julia-2
```

It makes the canister files. `--target llama-server` makes the files for `llama-server`, which
the canister does not run. The same script is in both Hugging Face repositories.

## Upload and load

```bash
python -m scripts.upload --network local --canister llama_cpp --canister-filename models/model.gguf models/onicai/Julia-2-GGUF/Julia-2-canister-Q8_0.gguf
```

```bash
icp canister call llama_cpp load_model '(record { args = vec {"--model"; "models/model.gguf"; "--no-warmup"; "-c"; "4096"; "-b"; "64"; "-ub"; "64"; "-fa"; "off"; "--cache-type-k"; "f32"; "--cache-type-v"; "f32"} })' -e local
```

- The arguments are those of Kev-0.8B, which has the same base architecture; its guide
  explains them ([README-decision-model-kev-0.8b.md](README-decision-model-kev-0.8b.md#load-the-model)).
- `--batch-size` must be at least 8. It does not limit the length of a question.
- Do not pass `-np` / `--parallel`: the stored state needs one sequence.

```bash
icp canister call llama_cpp set_max_tokens '(record { max_tokens_query = 0 : nat64; max_tokens_update = 0 : nat64 })' -e local
```

`0` is the best setting: each message measures its own cost and stops before the IC's limit.

# Ask

One call stores the message and answers two questions about it:

```bash
icp canister call llama_cpp run_decision_full '(record { state = variant { Text = "Hi, I ordered a pair of running shoes (order 88213) ten days ago. The tracking page has said \"label created\" since the 3rd and nothing has moved." }; questions = vec { record { id = "intent"; kind = variant { choice }; instructions = "What does the customer want?" }; record { id = "late"; kind = variant { noul }; instructions = "Is the parcel late?" } }; options = vec { record { question_id = "intent"; key = "refund"; description = "Money back for the order" }; record { question_id = "intent"; key = "cancel"; description = "Stop the order" }; record { question_id = "intent"; key = "track"; description = "Find out where the parcel is" }; record { question_id = "intent"; key = "other"; description = "Anything else" } } })' -e local
```

The reply (shortened; it also has the probability of every option): `intent` is `track`, with
probability 0.987 and so a confidence of 0.982, and `late` is yes with probability 0.889.

```candid
(variant { Ok = record {
  answers = vec { record { id = "intent"; choice = "track"; confidence = 0.982 }; record { id = "late"; yes = 0.889 } };
  pending = vec {}; state_tokens = opt 44; state_tokens_remaining = opt 0; state_key = opt "d106fc962b0a1dfe";
  input_tokens = 132; instructions = opt 189_848_932_675
} })
```

A second request with the same state reads only its questions. A request whose state starts
with a stored one reads only what was added.

# How a question is read

- **The state** is stored per caller, as for Kev-0.8B: scopes, pins, caps and the cleanup
  timer work the same way. See
  [Serving many users through one caller](README-decision-model-kev-0.8b.md#serving-many-users-through-one-caller).
  The caps also apply to the questions that are half done, counted apart: 8 per scope and 256
  in the canister. Over that, calls running side by side remove each other's progress, and
  `run_decision_full` then stops with questions still `pending`. Use a scope per user.
- **A question** that does not fit one message continues in the next from its own
  checkpoint, so a question of any length works, up to the `--ctx-size`. With `run_decision`,
  re-send the request until `pending` is empty.
- **The answer** is read from the first outputs of Julia-2's own readout, one per option, at
  the last token.

# Limits

- Stored states, half-done questions and saved answers are not tied to the weights. When you
  replace the gguf by other weights with the same name and size, send the requests with a new
  `scope`, so nothing stored is reused. `remove_decision_scope` then removes the caller's files
  of an old scope, pinned states included. It cannot remove the files of requests without a
  `scope`: for those an admin runs the prompt-cache cleanup (`cache_cleanup_now`, or the timer,
  which is off until it is started). The cleanup keeps files younger than its time limit
  (`ttl_seconds`) and pinned states; `unpin_decision_state` with `scope = ""` unpins them.
- Special tokens written in the text, e.g. `<|im_end|>`, are read as such, as in Julia-2's own
  runtime (Kev-0.8B gets them as plain text). Remove them from untrusted text if that matters.
- Text only. Pictures, speech and live calls are not supported.
- 255 options per question; a longer list is an `Err`. See the accuracy above for long lists.
- The state and the longest question together must fit `--ctx-size`.
- A JSON list as state is put in the prompt as JSON. Julia-2's own runtime reads a list as
  separate parts, which changes the probabilities a little.
- It does not calculate: work out sums and dates first, and put them in the state.

# Optional: run the smoke tests

Run them as the identity that deployed the canister. Some tests also call as a second identity
that is not a controller:

```bash
icp identity new llama-cpp-other-user --storage plaintext   # once
DECISION_MODEL=julia-2 pytest -vv --network local --identity "$(icp identity default)" test/test_decision.py
```
