# mq-bridge-onnx

Local ONNX inference for [mq-bridge](https://github.com/marcomq/mq-bridge), as a
native plugin. It adds one output-only endpoint, `onnx`, that answers every
message, so it works as a route output and inside `lookup`, and a middleware of
the same name that turns images and arrays into tensors for it. The endpoint's
`task` picks the answer:

| `task` | Input | Answer |
| --- | --- | --- |
| `embeddings` | a text template, plus optional numbers | a JSON array of floats, like `openai_embeddings` |
| `score` | numeric feature templates | a JSON object of the model's outputs |
| `tensor` | a tensor per message, from the `onnx` middleware | the model's outputs, or one vector such as an image embedding |
| `transcribe` | speech as WAV, or audio from the `onnx` middleware | `{"text": ..., "words": [...]}` |
| `generate` | a prompt, for [simple uses](#limits) of a small language model | `{"content": ..., "stop_type": ..., ...}` |

`score` evaluates a model on one row of numbers per message and returns what
the model computes for it: a class, probabilities, a value or any other output.
It works with any ONNX model that has one numeric input. ONNX Runtime is linked into the library, so nothing else has to
be installed. Nothing is trained here: bring your own model files.

## Install

You need mq-bridge 1.0.1 or newer: the `mqb` CLI (`brew install marcomq/tap/mq-bridge-app`,
other ways in its [install guide](https://marcomq.github.io/mq-bridge/INSTALL.html)),
or the mq-bridge library for Python, Node.js or Rust. Then install the plugin:

| Where | Command |
| --- | --- |
| Homebrew: macOS arm64, Linux | `brew install marcomq/tap/mq-bridge-onnx` |
| Conda: Windows, macOS arm64, Linux | `conda install -c marcomq -c conda-forge mq-bridge-onnx` |
| Script: macOS arm64, Linux | `curl -fsSL https://raw.githubusercontent.com/marcomq/mq-bridge-onnx/main/install.sh \| sh` |
| Python | `pip install mq-bridge mq-bridge-onnx`, then `mq_bridge_onnx.register()` |
| Node.js | `npm install mq-bridge mq-bridge-onnx`, then `register()` from `"mq-bridge-onnx"` |
| Rust | `cargo add mq-bridge mq-bridge-onnx`, then `mq_bridge_onnx::register()?` |

Homebrew, Conda and the script put the library where `mqb` finds it by itself,
so nothing has to be configured. [install.sh](install.sh) downloads the latest
[release](https://github.com/marcomq/mq-bridge-onnx/releases), checks its sha256
and copies the library to `~/.local/share/mq-bridge/plugins`. A library
somewhere else is loaded with `MQB_PLUGIN_DIR=<dir>`, `mqb --plugin <file>` or a
`plugins:` list in the config.

There is no build for Intel macOS or musl (Alpine), since ONNX Runtime has no
prebuilt static library for them.

## Quick start

Download a model ([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
90 MB) and its tokenizer, write two lines of input and a route, then run it:

```sh
HF=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main
curl -fL --create-dirs -o models/all-MiniLM-L6-v2/model.onnx "$HF/onnx/model.onnx"
curl -fL -o models/all-MiniLM-L6-v2/tokenizer.json "$HF/tokenizer.json"

cat > articles.jsonl <<'JSON'
{"id": 1, "text": "The cat sits on the mat."}
{"id": 2, "text": "Stock markets fell sharply today."}
JSON

cat > embed.yaml <<'YAML'
routes:
  embed:
    exit_on_empty: true          # stop once the file is read
    startup_timeout_ms: 60000    # loading a model can take longer than the 5 s default
    input:
      file: { path: "articles.jsonl", format: raw }
    output:
      middlewares:
        - lookup:
            from:
              custom:
                name: onnx
                config:
                  task: embeddings
                  model: "models/all-MiniLM-L6-v2/model.onnx"
                  input: "${payload:text}"
            into: embedding
      file: { path: "vectors.jsonl", format: raw }
YAML

mqb --config embed.yaml --no-ui
```

`vectors.jsonl` then holds each input line with an `embedding` of 384 floats:

```json
{"id":1,"text":"The cat sits on the mat.","embedding":[0.1341771,-0.032900326,…]}
```

If `mqb` reports `Custom endpoint factory 'onnx' not found`, the plugin is not
installed where it looks; the message lists the directories it searched.

## Embeddings

```yaml
routes:
  embed:
    input:
      file: { path: "articles.jsonl" }
    output:
      custom:
        name: onnx
        config:
          task: embeddings
          model: "/models/all-MiniLM-L6-v2/model.onnx"
          input: "${payload:title} ${payload:body}"
          numbers: ["${payload:age_days}"]
```

| Field | Default | Meaning |
| --- | --- | --- |
| `task` | required | `embeddings` |
| `model` | required | path of the `.onnx` file |
| `tokenizer` | `tokenizer.json` next to the model | Hugging Face tokenizer file |
| `input` | required | template of the text to embed |
| `numbers` | `[]` | templates of numbers appended to the vector as given; missing = `null` |
| `max_len` | `128` | tokens per text; longer texts are cut |
| `max_batch` | `32` | texts per inference call |
| `threads` | `2` | CPU threads of one inference call |
| `pooling` | `mean` | `mean` (sentence-transformers) or `cls` (BGE), for models that return one vector per token |
| `normalize` | `true` | scale the text vector to length 1, before `numbers` are appended |
| `device` | `cpu` | `auto` lets ONNX Runtime choose, e.g. CoreML on macOS, whose memory is not bounded |

`numbers` are not scaled: scale them with `transform` first if their range
differs from the vector's.

## Scoring

```yaml
middlewares:
  - lookup:
      from:
        custom:
          name: onnx
          config:
            task: score
            model: "/models/churn.onnx"
            features: ["${payload:orders_30d}", "${payload:days_since_login}", "${payload:tickets}"]
      into: churn
```

The answer for a classifier is `{"label": 1, "probabilities": {"0": 0.017, "1": 0.983}}`.

| Field | Default | Meaning |
| --- | --- | --- |
| `task` | required | `score` |
| `model` | required | path of the `.onnx` file |
| `features` | required | one template per model feature, in model order |
| `outputs` | all | model outputs in the answer |
| `input_name` | the only input | model input the features go to |
| `max_batch` | `256` | rows per inference call |
| `threads` | `2` | CPU threads of one inference call |
| `device` | `cpu` | as above |

- A missing feature, `""` or `null` is NaN, which tree models treat as missing.
  `true` / `false` are 1 / 0. Anything else that is not a number fails that
  message alone.
- The feature count must match the model, or the endpoint does not start; so
  does a field the task does not read, such as `input` with `score`.
- An output of shape `[rows]` or `[rows, 1]` becomes a number per message, a
  wider one an array. A classifier's probability map (ONNX `ZipMap`) becomes an
  object keyed by class label, in label order.
- Features are numbers only; encode categorical values as numbers before
  training.

## Tensors and images

The `onnx` middleware decodes each message into a tensor: a PNG or JPEG image,
a JSON array, a NumPy `.npy` file or PCM / WAV audio, optionally base64 encoded.
A JSON object of arrays becomes one named tensor per field. Task `tensor`
stacks those tensors into batches, one per model input. An image embedding
with a CLIP or ViT vision model exported by Hugging Face Optimum:

```yaml
middlewares:
  - lookup:
      from:
        custom:
          name: onnx
          config:
            task: tensor
            model: "/models/clip-vision/model.onnx"
            vector: image_embeds
        middlewares:
          - custom:
              name: onnx
              config:
                decode: image
                from: "${payload:photo}"
                base64: true
                preprocessor: "/models/clip-vision/preprocessor_config.json"
      into: embedding
```

Middleware fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `decode` | required | `image`, `json`, `npy`, `pcm` or `wav` |
| `from` | the payload | template of the input, e.g. `${payload:photo}` |
| `base64` | `false` | decode base64 first; a `data:...;base64,` prefix is skipped |
| `dtype` | `float32` | json: `float32`, `float64`, `int32`, `int64` or `uint8` |
| `preprocessor` | none | image: a Hugging Face `preprocessor_config.json` to read the settings below from |
| `size` | none | image: resize to this shortest edge, or to `[height, width]` |
| `crop` | none | image: centre crop to this square, or to `[height, width]` |
| `rescale` | `1/255` | image: factor of each 0–255 pixel value |
| `mean`, `std` | none | image: per-channel normalisation, after rescaling |
| `format` | `s16le` | pcm: `s16le` or `f32le` samples |
| `channels` | `1` | pcm: interleaved channels, averaged to mono |
| `sample_rate` | none | pcm: rate in Hz, needed by `resample_to` |
| `resample_to` | none | pcm, wav: resample to this rate in Hz, e.g. `16000` |

An image becomes a `[3, height, width]` float32 tensor (channels first, RGB);
`image` needs the cargo feature `image`, which is on by default.
Audio becomes a mono `[samples]` float32 tensor in -1..1; `pcm` and `wav` need
the cargo feature `audio`, which is on by default and in the Python and npm packages.
The payload is the tensor's raw little-endian elements; the metadata names them:

| Metadata | Example |
| --- | --- |
| `tensor_dtype` | `float32` |
| `tensor_shape` | `3,224,224`, without the batch dimension |
| `tensor_names` | `input,state`, only for named tensors; `tensor_dtype` then lists one type per name and `tensor_shape` one shape per name, `;` separated, and the payload holds them one after another |
| `image_width`, `image_height` | the size before resizing |
| `image_preprocessing` | the settings applied, as JSON |
| `audio_sample_rate` | `16000`, the rate of the tensor's samples when known |
| `tensor_error` | why the message did not decode |

A message that does not decode keeps its payload and gets `tensor_error`; task
`tensor` then fails that message alone.

Task fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `task` | required | `tensor` |
| `model` | required | path of the `.onnx` file |
| `outputs` | all | model outputs in the answer, as an object like `score`'s |
| `vector` | none | answer with this one output as a flat vector instead |
| `pooling` | `mean` | `vector` of shape `[rows, tokens, dim]`: `mean` or `cls` |
| `normalize` | `true` | `vector`: scale to length 1 |
| `input_name` | the only input | model input the tensors go to |
| `inputs` | none | instead of `input_name`: each model input's source, see below |
| `max_batch` | `32` | messages per inference call |
| `threads`, `device` | as above | |

- Each tensor must match the model input's shape after the batch dimension;
  other shapes fail their message alone. Tensors of different free sizes
  (e.g. a model taking any image size) run in separate batches.
- Elements are cast to the model input's type, so `.npy` doubles feed a float
  model.
- Resampling is the `image` crate's, so pixels can differ slightly from
  Pillow's and embeddings slightly from Python's.

### Several inputs and streaming state

`inputs` maps each model input to a named tensor of the message (`from`,
defaulting to the input's name) or to a constant `value`. With
`batch: false` a tensor goes in whole, without a batch dimension in front,
which needs `max_batch: 1`. A model like Silero VAD takes its state from the
previous call; the caller carries it, sending each answer's `stateN` back as
`state` with its next chunk (zeros for the first):

```yaml
task: tensor
model: "/models/silero_vad.onnx"
max_batch: 1
inputs:
  input: {}                  # the chunk, [576] samples
  state: { batch: false }    # [2, 1, 128]
  sr: { value: 16000 }       # an int64 scalar
outputs: [output, stateN]
```

with the middleware's `decode: json` reading messages like
`{"input": [...], "state": [[[0, ...]], [[0, ...]]]}`. The endpoint itself keeps
no state, so streams need no key and stay in order as long as each caller waits
for its answer. `inputs` must name every model input. Once an input has
`batch: false`, every output is answered whole, as the model returns it:
`output` as `[[0.93]]` and `stateN` as `[2, 1, 128]`.

`state` names the output holding an input's next value, so the caller needn't
rename it. The answer carries `stateN` as `state`, or as the input's `from` if
set (and includes it even when `outputs` leaves it out), so you can send it back with the next chunk swapped
in. A message without the tensor starts from zeros of shape `zeros`, which
defaults to the input's shape when that has no free size:

```yaml
inputs:
  input: {}
  state: { batch: false, state: stateN, zeros: [2, 1, 128] }
  sr: { value: 16000 }
```

The first message is then just `{"input": [...]}`. A KV cache works the same way:
give each `past_key_values.*` input its `present.*` output as `state`. A constant for an input
with a dynamic first dimension also needs `max_batch: 1`. A message with one
unnamed tensor feeds the only input that takes one, whatever that input's name;
a named tensor is matched by the input's `from`, which defaults to the input's name.

## Speech to text

Task `transcribe` turns speech into text with
[Parakeet TDT](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx)
(25 European languages, detected by itself). `model` is the model's folder, with
`encoder-model.onnx` and its weights `encoder-model.onnx.data`,
`decoder_joint-model.onnx` (or their `.int8.` exports, which need no `.data`)
and `vocab.txt`. WAV files from S3 to Kafka:

```yaml
output:
  custom:
    name: onnx
    config:
      task: transcribe
      model: "/models/parakeet-tdt-0.6b-v3"
```

A payload is read as a WAV file. For raw PCM, a JSON field or base64, decode
the audio with the `onnx` middleware first (`decode: pcm` needs `sample_rate`).
Any rate is resampled to 16 kHz. The answer is

```json
{"text": "Hallo, ich teste.", "words": [{"text": "Hallo", "start": 0.0, "end": 0.4}, ...]}
```

with times in seconds; punctuation marks are words of their own. Audio shorter
than 0.1 s answers empty text; audio longer than 10 minutes fails its message,
since the encoder's memory grows fast with length. The model runs
on one thread of its own, one message after another, on the CPU; `threads`
(default `2`) is all it reads besides `model`. It suits finished segments of up
to a few minutes, not streaming. It needs the cargo feature `asr`, which is on
by default and in the Python and npm packages: it adds `parakeet-rs`, `ndarray`,
`realfft` and tokenizers' `onig` (built from C), about 1 MB of plugin. Rust
programs that do not transcribe can leave it out with `default-features = false`.
On an Apple M1 with 4 threads the int8 export transcribes 10 s of speech in
0.56 s, at a peak of about 840 MB.

## Text generation

Task `generate` is for very simple uses of small language models in a route, such
as a short answer per message; see its [limits](#limits). For anything more, use
[mistral.rs](https://github.com/EricLBuehler/mistral.rs) or
[llama.cpp](https://github.com/ggml-org/llama.cpp).

It continues a prompt with a decoder-only language model exported
with its KV cache, as [optimum](https://huggingface.co/docs/optimum),
onnx-community and [onnxruntime-genai](https://github.com/microsoft/onnxruntime-genai)'s
model builder export them. With [uv](https://docs.astral.sh/uv/) installed, one
command from this repository prepares a model and prints its configuration, chat
markup included:

```sh
uv run scripts/import_llm.py Qwen/Qwen2.5-0.5B-Instruct
```

```yaml
output:
  custom:
    name: onnx
    config:
      task: generate
      model: "/models/Qwen2.5-0.5B-Instruct/model.onnx"
      input: "<|im_start|>user\n${payload:question}<|im_end|>\n<|im_start|>assistant\n"
      n_predict: 200
      slot_save_path: "/var/cache/mqb/kv"  # optional, see Prefix cache
```

| Field | Default | Meaning |
| --- | --- | --- |
| `input` | none | template of the prompt, chat markup included; without it, messages are [requests](#coming-from-llamacpp) |
| `tokenizer` | `tokenizer.json` next to the model | Hugging Face tokenizer file |
| `n_predict` | `256` | most tokens generated per message; `-1`: up to the model's context length, which must be known; `0`: only read the prompt |
| `max_batch` | `8` | most prompts generated together, see [Batches](#batches) |
| `slot_save_path` | off | folder of the [prefix cache](#prefix-cache) |
| `cache_prompt` | `true` | whether prompts use `slot_save_path` |
| `cache_disk` | `1024` | most MiB kept in `slot_save_path` |
| `threads`, `device` | as above | |

The answer is

```json
{"content": "Paris.", "stop": true, "stop_type": "eos", "tokens_evaluated": 31, "tokens_cached": 0,
 "timings": {"cache_n": 0, "prompt_n": 31, "predicted_n": 3}}
```

with `stop_type` `limit` when `n_predict` or the context length cut it. Of the
prompt's `tokens_evaluated` tokens, `tokens_cached` came from the prefix cache.
Generation stops at the
`eos_token_id`s of `generation_config.json` (else `config.json`, else the
builder's `genai_config.json`) next to the model or in the folder above. Tokens
are picked greedily. The task feeds `input_ids`, `attention_mask`,
`position_ids`, `use_cache_branch` and each `past_key_values.*` input from its
`present.*` output, as float tensors. Without `slot_save_path`, the KV cache
lives only while a batch is generated. On the CPU, models with `GroupQueryAttention` add to it in place
instead of copying it for each token; a test when the model opens checks that
this keeps its logits. The task needs the cargo feature `generate`, which is on
by default and adds only `sha2`, which mq-bridge itself already needs.

### Limits

- **Output:** the likeliest token is always picked. There is no sampling, repeat
  penalty, stop words, or output constrained to a grammar or JSON schema, so check
  answers before relying on their format. Small models can also ignore
  instructions: asked for one of four categories, SmolLM2-135M-Instruct named none
  of them for any of eight support tickets. Try your model on your own messages.
- **Interaction:** each answer arrives whole. There is no streaming, cancelling,
  chat template or tool calling, and no session that keeps a chat in memory: each
  prompt must hold the whole chat. The [prefix cache](#prefix-cache) only saves
  reading its beginning again.
- **Models:** text only, in one ONNX graph that takes `input_ids` and float32 KV
  caches. Models with float16 caches, recurrent state or a separate embedding
  graph, such as the onnx-community export of Gemma 4 E2B, do not open. GGUF files
  are not supported.
- **Throughput:** a model works on one batch at a time, and no prompt joins a
  running batch. Prompts are often computed one by one, see [Batches](#batches).
  Only on the CPU are KV caches updated in place and kept in the prefix cache.

### Coming from llama.cpp

Fields are named as in llama.cpp where they mean the same:

| llama.cpp | Here | Difference |
| --- | --- | --- |
| `--model`, `--threads` | `model`, `threads` | an ONNX model; 2 threads by default |
| `--n-predict` | `n_predict` | 256 by default, not -1 |
| `--cache-prompt` | `cache_prompt` | needs `slot_save_path`; without it, nothing is kept between messages |
| `--slot-save-path` | `slot_save_path` | saves and loads by itself, without slots or file names |
| `--cache-ram` | `cache_disk` | also in MiB, but on disk |

Without `input`, each message is a request like one to `/completion`:

```json
{"prompt": "The capital of France is", "n_predict": 16, "cache_prompt": true}
```

`prompt` must be a string. `n_predict` and `cache_prompt` replace the configured
values. Anything that would silently change the answer fails its own message and
is named in the error:

- `temperature` must be absent or at most 0, as tokens are always picked greedily;
  llama.cpp's default is 0.8. `top_k`, `top_p`, `min_p` and `seed` then change
  nothing and are ignored.
- `stream: false`, `stop: []`, `return_tokens: false`, `id_slot: -1` and
  `n_cache_reuse: 0` are accepted, other values of these are not.
- All other fields fail, unless they are null.

With `input`, messages can be anything, and only the configured values apply.

Answers have the names of `/completion`'s, with these differences: `limit` also
stands for the end of the context, `predicted_n` does not count the stop token,
`timings`, which llama.cpp describes for `/v1/chat/completions`, has no times, and
other fields are missing. There is no `/slots`, `/v1/*`, chat template, streaming,
sampling or stop words, so this is no drop-in replacement for `llama-server`.

### Prefix cache

With `slot_save_path`, prompts that begin like an earlier one resume from its KV
cache, also after a restart: a long system prompt, or a chat whose history grows.
The cache is kept in blocks of 64 prompt tokens, and prompts share
the blocks of their common beginning. Only whole blocks count, and at least the
prompt's last two tokens are always computed: int8 kernels can round a single
token differently, which can change the answer. For the same reason, answers are
not stored, as their tokens are computed one by one. A chat's next turn computes
the last answer again and then stores it with the prompt.

To fill the cache ahead, send the common beginning with `n_predict: 0`.

- **Models:** it needs `device: cpu` and a model with `GroupQueryAttention`. A
  test when the model opens checks on two sample prompts that resuming keeps their
  logits, but not for every prompt. If it fails, a warning is logged and prompts
  are computed as without the cache.
- **Batches:** prompts that use the cache run one at a time. Those with
  `cache_prompt: false` are batched as before. Blocks are read and written while
  the model waits.
- **Size:** each token takes layers × 2 × KV heads × head size × 4 bytes. By that
  formula, 1,000 tokens take about 25 MB for Qwen2.5-0.5B and about 229 MB for
  Llama-3.2-3B. Beyond `cache_disk`, the blocks not used for longest are deleted
  until 90 % of it is left. Processes may share a folder, but after opening, each
  counts only its own new blocks. If none of them reaches the limit by its own
  count, the folder stays over it until one does, or until an endpoint that uses
  the folder opens again: both check the size of the whole folder. Whether loading
  is faster than computing depends on the model and the disk.
- **Changed models:** blocks belong to the contents of the model file, of the
  external weights it names, and of all other files next to it except `.onnx`
  ones. The model's folder does not matter, so blocks can be copied to another
  machine with the same model. All these files are read once when the model opens.
  `slot_save_path` must not
  be the model's own folder; a folder inside it is fine. A new version of this
  crate or another CPU architecture starts afresh. CPUs of one architecture can
  still round differently, and the test covers only the one it runs on.
- **Errors:** damaged blocks are deleted and computed again. If the folder cannot
  be created or read, the endpoint does not open; later errors are only logged.
- **Privacy:** prompts may be recoverable from stored blocks. On Unix, new folders
  and blocks are readable by their owner only; an existing folder keeps its
  permissions. `tokens_cached` and the response time can reveal whether someone
  else sent the same beginning, so tenants that do not trust each other need
  folders of their own. Whoever can write to the folder can change answers: the
  checksums find damage, not tampering.

### Importing a model

`scripts/import_llm.py` writes a new folder with an int4 model for the CPU:

- By default it takes a ready-made `model_q4.onnx` of the model's own repository,
  of the one with `-ONNX` after its name, else of onnx-community, and prints which
  one. It sets `accuracy_level` 4 so that ONNX Runtime may compute in int8. Where
  the model's structure allows it, it also stores float embeddings that the
  output layer shares in 8 bits, and computes logits for the last token only.
- With `--torch`, for models without such an export, it builds the model with
  PyTorch, which uv installs into an environment of its own, on Linux without
  CUDA. PyTorch loads the model's original weights, so this takes a lot of
  memory: with 8 GB of RAM, better not.

The default never loads the whole model: importing Qwen2.5-0.5B-Instruct (777 MB,
then 386 MB) took up to 380 MB of memory, plus mapped file pages that the system
can free at any time. In `mqb`, 24 prompts then took about 550 MB, or 820 MB with
such pages.

Gated models need `hf auth login` first. Other exports run without the script,
but often much slower. Qwen2.5-0.5B-Instruct, one prompt, 60 tokens, on an Apple
M1 CPU with 4 threads:

| Model | Tokens/s |
| --- | --- |
| onnx-community `model_q4.onnx` | 13 |
| onnx-community `model_int8.onnx` | 15 |
| imported | about 100 |

### Batches

Prompts with the same number of tokens and the same `n_predict` are generated
together, unless they use the [prefix cache](#prefix-cache). Those of other
lengths are padded on the left to join them only if that keeps the model's
logits, which is tested on this CPU with sample prompts when the model opens,
and if the longest prompt plus `n_predict` fits the model's context length.
Padding changes the answers of many fused or int8-computing exports, so for these
only prompts of equal length are batched, as for the imported Qwen2.5-0.5B and
SmolLM2 models on an Apple M1. `max_batch` then rarely makes a difference.

Avoid dynamically quantized exports (`model_int8.onnx`, `model_quantized.onnx`):
they scale a whole batch at once, so even prompts of equal length change each
other's answers. Set `max_batch: 1` to rule out any effect of other prompts.

## URIs

```sh
mqb copy articles.jsonl "onnx+embeddings:///models/minilm/model.onnx?input=\${payload:body}&max_len=256"
```

The task follows the `+`, and the path is the model file: `onnx+score:///models/a.onnx`
is absolute, `onnx+score:models/a.onnx` relative. Every other field is a query
parameter; a list is comma separated.

## Memory

Peak resident memory is set mostly by `max_batch` × `max_len`, and grows with
the square of `max_len` (attention), not by the model's size. The endpoint runs
one batch of the largest shape at startup and logs the peak, so a pod can be
sized from that log line. Measured with all-MiniLM-L6-v2 (fp32, 90 MB) on the
CPU, 2 threads, Apple M1:

| `max_batch` × `max_len` | Peak |
| --- | --- |
| model loaded, no batch | 250 MB |
| 8 × 128 | 298 MB |
| 32 × 128 | 344 MB |
| 32 × 256 | 886 MB |

The int8 model loads in 89 MB, but its vectors differ from the fp32 ones
(cosine 0.97–0.99), so do not mix the two in one index.

## Development

```sh
cargo test
```

`tests/models.rs` also checks MiniLM against reference vectors when
`MQB_ONNX_TEST_MODEL_DIR` names a folder with all-MiniLM-L6-v2's `model.onnx`
and `tokenizer.json`; it skips that test otherwise. `tests/fixtures/tiny_classifier.onnx`
is a 20 KB classifier made by `tests/fixtures/make_tiny_classifier.py`;
`tiny_tensor.onnx` and `tiny_image.onnx` are hand-built models of a few hundred
bytes, made by `tests/fixtures/make_tiny_tensor_models.py`.
The ignored transcribe test runs with
`cargo test --release --test models -- --ignored` when
`MQB_ONNX_TEST_PARAKEET_DIR` names the Parakeet folder and `MQB_ONNX_TEST_SPEECH_WAV`
a WAV of German speech saying "Hallo, ich teste … zweite Satz … Hörst du mich jetzt?"
(llm_pal's `testdata/de_48k.wav`).

The build downloads a prebuilt ONNX Runtime from pyke's CDN (checked by sha256).
Set `ORT_LIB_LOCATION` to a local ONNX Runtime build to build offline.

To build against an unreleased mq-bridge checkout, add `.cargo/config.toml`:

```toml
[patch.crates-io]
mq-bridge = { path = "../mq-bridge" }
```

To release, run `python3 scripts/set_version.py X.Y.Z`, commit, and push the tag
`X.Y.Z`. The publishing prerequisites (trusted publishers, tap deploy key,
Anaconda token) are listed in mq-bridge's `examples/plugin-template/README.md`.
