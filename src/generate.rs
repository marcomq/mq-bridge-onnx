//  mq-bridge-onnx
//  © Copyright 2026, by Marco Mengelkoch
//  Licensed under MIT OR Apache-2.0, see LICENSE file for more details
//  git clone https://github.com/marcomq/mq-bridge-onnx

//! Task `generate`: a prompt to its continuation by a decoder-only language model
//! exported with its KV cache, as optimum and onnx-community export them. The
//! tokens are picked greedily, one model call each. With `slot_save_path`, the
//! cache outlives the message, see [`crate::prefix_cache`]. Requests and answers
//! are named like those of llama.cpp's `/completion`.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, anyhow, bail};
use async_trait::async_trait;
use ort::logging::LogLevel;
use ort::memory::{Allocator, MemoryInfo};
use ort::session::{IoBinding, RunOptions, Session};
use ort::value::{DynValue, Tensor, TensorElementType, ValueType};
use serde_json::{Map, Value, json};
use tokenizers::Tokenizer;

use crate::config::{GenerateConfig, OnnxDevice};
use crate::prefix_cache::{BLOCK, PrefixCache};
use crate::runtime::{self as onnx, OnnxModel};
use crate::{model_name, scoring};
use mq_bridge::CanonicalMessage;
use mq_bridge::SentBatch;
use mq_bridge::errors::PublisherError;
use mq_bridge::support::interpolation::CompiledTemplate;
use mq_bridge::traits::MessagePublisher;

const DEFAULT_N_PREDICT: usize = 256;
const DEFAULT_CACHE_DISK: u64 = 1024;
const DEFAULT_MAX_BATCH: usize = 8;
/// Largest change of a logit by padding, sharing or resuming, relative to the largest logit.
const TOLERANCE: f32 = 1e-3;
/// How many tokens a shared cache grows by: never for the default `n_predict`, as
/// growing takes extra memory. The test model is too short for more than a few.
const CACHE_STEP: usize = if cfg!(test) { 16 } else { DEFAULT_N_PREDICT };
const PAST: &str = "past_key_values";

/// A `past_key_values.*` input of shape `[batch, heads, tokens, dim]` and the
/// `present.*` output that follows it.
struct Cache {
    input: String,
    output: String,
    heads: usize,
    dim: usize,
}

struct Plan {
    caches: Vec<Cache>,
    mask: bool,
    positions: bool,
    /// The `use_cache_branch` input of a merged decoder export.
    branch: bool,
    eos: Vec<u32>,
    /// `max_position_embeddings` of `config.json`: most tokens of prompt and answer.
    context: Option<usize>,
    /// One past the tokenizer's highest id, as ids may have gaps; logits from there on are padding.
    vocab: usize,
    /// Most prompts generated together.
    max_batch: usize,
    /// Pads prompts of a batch on the left to the longest; else they are of one length.
    pads: bool,
    /// The model adds to the cache in place, see [`share_caches`].
    shares: bool,
    /// Where prompts find and leave their caches; needs `shares`.
    prefix: Option<PrefixCache>,
}

/// What a message asks for.
#[derive(Debug, Clone)]
struct Request {
    prompt: String,
    /// As in the configuration: -1 for up to the context length.
    n_predict: i64,
    cache_prompt: bool,
}

/// A request ready to run, for the message at `index`.
struct Job {
    index: usize,
    ids: Vec<u32>,
    max_tokens: usize,
    /// Uses `Plan::prefix`, so it runs alone.
    resumes: bool,
}

/// Fewest tokens of a prompt to compute. Kernels that quantize activations can
/// round a single one differently, and change logits as much as padding can.
const MIN_COMPUTED: usize = 2;

/// Continues a single prompt from stored values of its shared caches.
struct Resume<'a> {
    /// Fills the caches and returns how many of the prompt's tokens they now hold,
    /// which must leave at least one to read.
    load: &'a mut dyn FnMut(&mut [Tensor<f32>]) -> usize,
    /// Gets the caches at the end, unless a logit was not finite. Only what they hold
    /// of the prompt can be resumed from: the answer's tokens were computed one by one.
    save: &'a mut dyn FnMut(&[Tensor<f32>]),
}

pub(crate) struct OnnxGeneratePublisher {
    model: Arc<OnnxModel>,
    tokenizer: Arc<Tokenizer>,
    plan: Arc<Plan>,
    /// Without it, messages are requests of their own.
    input: Option<CompiledTemplate>,
    /// What a request does not say; its prompt is empty.
    defaults: Request,
}

impl OnnxGeneratePublisher {
    pub(crate) async fn new(config: GenerateConfig) -> anyhow::Result<Self> {
        let input = config.input.as_deref();
        let input = input
            .map(|input| CompiledTemplate::compile(input, None).context("input"))
            .transpose()?;
        let defaults = Request {
            prompt: String::new(),
            n_predict: config.n_predict.unwrap_or(DEFAULT_N_PREDICT as i64),
            cache_prompt: config.cache_prompt.unwrap_or(true),
        };
        let max_batch = config.max_batch.unwrap_or(DEFAULT_MAX_BATCH).max(1);
        let tokenizer_path = config.tokenizer.clone().unwrap_or_else(|| {
            Path::new(&config.model)
                .with_file_name("tokenizer.json")
                .to_string_lossy()
                .into_owned()
        });
        let mut tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow!("cannot read tokenizer '{tokenizer_path}': {e}"))?;
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(None)
            .map_err(|e| anyhow!("tokenizer '{tokenizer_path}': {e}"))?;
        let vocab = tokenizer
            .get_vocab(true)
            .into_values()
            .max()
            .map_or(0, |id| id as usize + 1);
        let (eos, context, head_dim) = hints_of(&config.model)?;
        max_tokens_of(defaults.n_predict, context)?;
        if eos.is_empty() {
            tracing::warn!(
                model = %config.model,
                "no `eos_token_id` in generation_config.json, config.json or genai_config.json; generation stops at `n_predict`"
            );
        }
        let on_cpu = config.device == OnnxDevice::Cpu;
        let limit = config.cache_disk.unwrap_or(DEFAULT_CACHE_DISK);
        let store = config
            .slot_save_path
            .map(|folder| (folder, limit.saturating_mul(1024 * 1024)));
        let (model, plan) = onnx::open_and_warm_up(
            "onnx generate",
            config.model,
            config.threads.unwrap_or(onnx::DEFAULT_THREADS),
            config.device,
            move |model| {
                let mut plan = Plan {
                    eos,
                    context,
                    vocab,
                    ..plan_for(model, max_batch, head_dim)?
                };
                let prompts = vec![&[0][..]; max_batch];
                let resumes = model.with_session(|session| {
                    generate(session, &plan, &prompts, 1, None, |_, logits| {
                        argmax(logits)
                    })?;
                    plan.shares = on_cpu
                        && plan.mask
                        && !plan.branch
                        && sharing_is_harmless(session, &mut plan).unwrap_or(false);
                    plan.pads = max_batch > 1
                        && plan.mask
                        && plan.positions
                        && padding_is_harmless(session, &plan).unwrap_or(false);
                    Ok(store.is_some()
                        && plan.shares
                        && resuming_is_harmless(session, &plan).unwrap_or(false))
                })?;
                // Only now, as the tests above must not store anything.
                match store {
                    Some((folder, limit)) if resumes => {
                        let layout = layout_of(&plan);
                        plan.prefix = Some(PrefixCache::open(&folder, limit, &model.path, &layout)?);
                    }
                    Some(_) => tracing::warn!(
                        model = %model.path,
                        "`slot_save_path` is not used: it needs `device` cpu and a model with GroupQueryAttention whose answers do not change when a prompt is resumed"
                    ),
                    None => {}
                }
                if max_batch > 1 && !plan.pads {
                    tracing::info!(
                        model = %model.path,
                        "padding would change this model's answers; only prompts of equal length are batched"
                    );
                }
                Ok((plan, Some(format!("{max_batch} prompts × 1 token"))))
            },
        )
        .await?;
        Ok(Self {
            model,
            tokenizer: Arc::new(tokenizer),
            plan: Arc::new(plan),
            input,
            defaults,
        })
    }

    async fn answer(&self, messages: &[CanonicalMessage]) -> Vec<Result<Value, PublisherError>> {
        let requests: Vec<anyhow::Result<Request>> = messages
            .iter()
            .map(|message| match &self.input {
                Some(input) => Ok(Request {
                    prompt: String::from_utf8_lossy(&input.render(Some(message))).into_owned(),
                    ..self.defaults.clone()
                }),
                None => request_of(&message.payload, &self.defaults),
            })
            .collect();
        let count = requests.len();
        let tokenizer = self.tokenizer.clone();
        let plan = self.plan.clone();
        let answered = onnx::infer(self.model.clone(), move |model| {
            Ok(answer_all(model, &tokenizer, &plan, requests))
        })
        .await;
        match answered {
            Ok(answers) => answers
                .into_iter()
                .map(|a| a.map_err(|e| PublisherError::NonRetryable(anyhow!("{e}"))))
                .collect(),
            Err(e) => {
                let reason = e.to_string();
                (0..count)
                    .map(|_| Err(PublisherError::NonRetryable(anyhow!("{reason}"))))
                    .collect()
            }
        }
    }
}

/// Reads a request to llama.cpp's `/completion`. What would change the answer but
/// is not supported fails; null stands for the default, as in llama.cpp.
fn request_of(payload: &[u8], defaults: &Request) -> anyhow::Result<Request> {
    let fields: Map<String, Value> = serde_json::from_slice(payload)
        .context("without `input`, the message must be a JSON object with a `prompt`")?;
    let mut request = defaults.clone();
    let mut prompt = None;
    for (name, value) in fields.iter().filter(|(_, value)| !value.is_null()) {
        match name.as_str() {
            "prompt" => prompt = Some(value.as_str().context("`prompt` must be a string")?),
            "n_predict" => {
                request.n_predict = value
                    .as_i64()
                    .filter(|n| *n >= -1)
                    .context("`n_predict` must be -1, 0 or a positive integer")?;
            }
            "cache_prompt" => {
                request.cache_prompt = value
                    .as_bool()
                    .context("`cache_prompt` must be true or false")?;
            }
            "temperature" if value.as_f64().is_some_and(|t| t <= 0.0) => {}
            "temperature" => bail!("`temperature` must be 0: tokens are picked greedily"),
            // Without effect on greedily picked tokens.
            "top_k" | "top_p" | "min_p" | "seed" => {}
            "stream" | "return_tokens" if *value == json!(false) => {}
            "stop" if *value == json!([]) => {}
            "id_slot" if *value == json!(-1) => {}
            "n_cache_reuse" if *value == json!(0) => {}
            "stream" | "return_tokens" | "stop" | "id_slot" | "n_cache_reuse" => {
                bail!("this value of `{name}` is not supported")
            }
            _ => bail!("`{name}` is not supported"),
        }
    }
    request.prompt = prompt.context("`prompt` is missing")?.to_string();
    Ok(request)
}

/// Generation ends at the context length anyway, so -1 sets no other limit.
fn max_tokens_of(n_predict: i64, context: Option<usize>) -> anyhow::Result<usize> {
    if n_predict < 0 && context.is_none() {
        bail!(
            "`n_predict` -1 needs the model's context length, which neither config.json nor genai_config.json gives"
        );
    }
    Ok(usize::try_from(n_predict).unwrap_or(usize::MAX))
}

/// The stop tokens of the model's `generation_config.json`, else its `config.json`,
/// the context length of its `config.json` and the cache's last dimension. What is
/// missing comes from the `genai_config.json` of onnxruntime-genai's builder. All are
/// looked for next to the model and in the folder above, as onnx-community keeps them.
fn hints_of(model: &str) -> anyhow::Result<(Vec<u32>, Option<usize>, Option<usize>)> {
    let read = |file: &str| -> anyhow::Result<Option<Value>> {
        let folder = Path::new(model).parent();
        for path in [folder, folder.and_then(Path::parent)]
            .into_iter()
            .flatten()
            .map(|f| f.join(file))
        {
            let failed = || format!("cannot read '{}'", path.display());
            match std::fs::read_to_string(&path) {
                Ok(text) => return serde_json::from_str(&text).map(Some).with_context(failed),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e).with_context(failed),
            }
        }
        Ok(None)
    };
    let (generation, config) = (read("generation_config.json")?, read("config.json")?);
    let genai = read("genai_config.json")?.map(|c| c["model"].clone());
    let eos = [&generation, &config, &genai]
        .into_iter()
        .flatten()
        .map(|c| match &c["eos_token_id"] {
            Value::Array(ids) => ids.iter().filter_map(Value::as_u64).collect(),
            id => id.as_u64().into_iter().collect::<Vec<_>>(),
        })
        .find(|ids| !ids.is_empty())
        .unwrap_or_default();
    let size = |value: &Value| value.as_u64().and_then(|n| usize::try_from(n).ok());
    let limit = |c: &Option<Value>, field: &str| c.as_ref().and_then(|c| size(&c[field]));
    let context = limit(&config, "max_position_embeddings")
        .map(|n| (n, "`max_position_embeddings` in config.json"))
        .or_else(|| {
            limit(&genai, "context_length")
                .map(|n| (n, "`model.context_length` in genai_config.json"))
        });
    if let Some((0, place)) = context {
        bail!("{place} of model '{model}' is 0; the context length must be positive");
    }
    let context = context.map(|(n, _)| n);
    let head_dim = genai
        .as_ref()
        .and_then(|c| size(&c["decoder"]["head_size"]));
    let eos = eos
        .into_iter()
        .filter_map(|id| u32::try_from(id).ok())
        .collect();
    Ok((eos, context, head_dim))
}

/// Checks the model's inputs and outputs once, when it opens.
/// `head_dim` stands in for a cache dimension the model leaves open.
fn plan_for(model: &OnnxModel, max_batch: usize, head_dim: Option<usize>) -> anyhow::Result<Plan> {
    let outputs = model.outputs();
    let output_type = |name: &str| outputs.iter().find(|(n, _)| n == name).map(|(_, t)| t);
    if output_type("logits").and_then(ValueType::tensor_type) != Some(TensorElementType::Float32) {
        bail!(
            "ONNX model '{}' has no float output 'logits'; task \"generate\" needs a decoder-only language model",
            model.path
        );
    }
    let int64 = |name: &str, ty: &ValueType| {
        if ty.tensor_type() != Some(TensorElementType::Int64) {
            bail!("ONNX model input '{name}' is {ty}; task \"generate\" feeds it int64");
        }
        Ok(())
    };
    let (mut caches, mut mask, mut positions, mut branch, mut ids) =
        (Vec::new(), false, false, false, false);
    for (name, ty) in model.inputs() {
        match name.as_str() {
            "input_ids" => {
                ids = true;
                int64(&name, &ty)?;
                let shape = ty.tensor_shape().map(|s| s.to_vec()).unwrap_or_default();
                scoring::check_batch(&name, shape.first().copied().unwrap_or(-1), max_batch)?;
            }
            "attention_mask" => {
                mask = true;
                int64(&name, &ty)?;
            }
            "position_ids" => {
                positions = true;
                int64(&name, &ty)?;
            }
            "use_cache_branch" => {
                branch = true;
                if ty.tensor_type() != Some(TensorElementType::Bool) {
                    bail!("ONNX model input '{name}' is {ty}; task \"generate\" feeds it bool");
                }
            }
            _ if name.starts_with(PAST) => {
                let output = name.replacen(PAST, "present", 1);
                if output_type(&output).is_none() {
                    bail!("ONNX model input '{name}' has no output '{output}' to follow it");
                }
                let shape = ty.tensor_shape().map(|s| s.to_vec()).unwrap_or_default();
                let (Some(TensorElementType::Float32), [batch, heads, _, dim]) =
                    (ty.tensor_type(), shape.as_slice())
                else {
                    bail!(
                        "ONNX model input '{name}' is {ty}; task \"generate\" feeds a float cache [batch, heads, tokens, dim]"
                    );
                };
                let dim = usize::try_from(*dim).ok().filter(|d| *d > 0).or(head_dim);
                let (true, Some(dim)) = (*heads > 0, dim) else {
                    bail!(
                        "ONNX model input '{name}' has no fixed heads and dim: {shape:?}, and no genai_config.json gives its `head_size`"
                    );
                };
                scoring::check_batch(&name, *batch, max_batch)?;
                caches.push(Cache {
                    input: name,
                    output,
                    heads: *heads as usize,
                    dim,
                });
            }
            _ => bail!(
                "ONNX model input '{name}' is not one task \"generate\" feeds: input_ids, attention_mask, position_ids, use_cache_branch or {PAST}.*"
            ),
        }
    }
    if !ids {
        bail!("ONNX model '{}' has no input 'input_ids'", model.path);
    }
    if caches.is_empty() {
        bail!(
            "ONNX model '{}' has no {PAST}.* inputs; export it with its KV cache",
            model.path
        );
    }
    Ok(Plan {
        caches,
        mask,
        positions,
        branch,
        eos: Vec::new(),
        context: None,
        vocab: usize::MAX,
        max_batch,
        pads: false,
        shares: false,
        prefix: None,
    })
}

/// Whether prompts get the same logits alone as padded next to a longer one, for
/// their first two tokens. Some exports count padding. Kernels that quantize
/// activations can turn its rounding differences, which depend on the CPU, into
/// large ones; a few tokens rarely show that, 64 did in each of 40 random prompts.
fn padding_is_harmless(session: &mut Session, plan: &Plan) -> anyhow::Result<bool> {
    let long = sample_prompt(plan);
    for (prompt, longer) in [(&long[..3], &long[..12]), (&long[..64], &long[..])] {
        let alone = first_logits(session, plan, &[prompt], None)?;
        let padded = first_logits(session, plan, &[prompt, longer], None)?;
        if !same_logits(&alone, &padded) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Spread over the vocabulary; the odd length is no multiple of a SIMD width.
fn sample_prompt(plan: &Plan) -> Vec<u32> {
    let vocab = plan.vocab.clamp(2, 1 << 20) as u32;
    (0..73).map(|i| 1 + i * 7919 % (vocab - 1)).collect()
}

/// Whether prompts get the same logits when their first block comes from an
/// earlier run. The kernels then compute fewer tokens at once, down to
/// [`MIN_COMPUTED`], which can round differently, see [`padding_is_harmless`].
fn resuming_is_harmless(session: &mut Session, plan: &Plan) -> anyhow::Result<bool> {
    let long = sample_prompt(plan);
    let mut block = Vec::new();
    let save = Resume {
        load: &mut |_| 0,
        save: &mut |buffers| block = read_block(plan, buffers, 0),
    };
    first_logits(session, plan, &[&long], Some(save))?;
    if block.is_empty() {
        return Ok(false);
    }
    for prompt in [&long[..], &long[..BLOCK + MIN_COMPUTED]] {
        let whole = first_logits(session, plan, &[prompt], None)?;
        let load = Resume {
            load: &mut |buffers| {
                write_block(plan, buffers, 0, &block);
                BLOCK
            },
            save: &mut |_| {},
        };
        let resumed = first_logits(session, plan, &[prompt], Some(load))?;
        if !same_logits(&whole, &resumed) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the model works with shared caches and gives the same logits. Only
/// GroupQueryAttention does; others return a longer cache than they were given.
fn sharing_is_harmless(session: &mut Session, plan: &mut Plan) -> anyhow::Result<bool> {
    let prompt = [0, 1, 0];
    let copied = first_logits(session, plan, &[&prompt], None)?;
    plan.shares = true;
    let shared = first_logits(session, plan, &[&prompt], None)?;
    Ok(same_logits(&copied, &shared))
}

/// The first prompt's logits for its first two tokens.
fn first_logits(
    session: &mut Session,
    plan: &Plan,
    prompts: &[&[u32]],
    resume: Option<Resume>,
) -> anyhow::Result<Vec<f32>> {
    // A stop token would end the generation before the cache is used.
    let vocab = plan.vocab.clamp(2, 1 << 20) as u32;
    let next = (1..vocab).find(|t| !plan.eos.contains(t)).unwrap_or(0);
    let mut seen = Vec::new();
    generate(session, plan, prompts, 2, resume, |row, logits| {
        if row == 0 {
            seen.extend_from_slice(logits);
        }
        next
    })?;
    Ok(seen)
}

fn same_logits(a: &[f32], b: &[f32]) -> bool {
    let largest = a.iter().fold(0f32, |max, x| max.max(x.abs()));
    let close = |(a, b): (&f32, &f32)| (a - b).abs() <= TOLERANCE * largest;
    a.len() == b.len() && a.iter().zip(b).all(close)
}

/// One answer per request. Prompts with the same limit run `max_batch` at a time,
/// shortest first so a batch pads little; a failed batch fails only its own
/// prompts. Prompts that use stored caches run alone.
fn answer_all(
    model: &OnnxModel,
    tokenizer: &Tokenizer,
    plan: &Plan,
    requests: Vec<anyhow::Result<Request>>,
) -> Vec<Result<Value, String>> {
    let mut answers: Vec<Option<Result<Value, String>>> = requests.iter().map(|_| None).collect();
    let mut ready = Vec::with_capacity(requests.len());
    for (index, request) in requests.into_iter().enumerate() {
        let job = request.and_then(|request| {
            Ok(Job {
                index,
                ids: encode(tokenizer, plan, &request.prompt)?,
                max_tokens: max_tokens_of(request.n_predict, plan.context)?,
                resumes: request.cache_prompt && plan.prefix.is_some(),
            })
        });
        match job {
            Ok(job) => ready.push(job),
            Err(e) => answers[index] = Some(Err(format!("{e:#}"))),
        }
    }
    ready.sort_by_key(|job| (job.max_tokens, job.resumes, job.ids.len()));
    // Padding and rows that go on must not take a batch past the context length.
    let fits = |job: &Job| {
        plan.context
            .is_none_or(|context| job.ids.len().saturating_add(job.max_tokens) <= context)
    };
    let chunks = ready
        .chunk_by(|a, b| {
            !a.resumes
                && !b.resumes
                && a.max_tokens == b.max_tokens
                && (a.ids.len() == b.ids.len() || plan.pads && fits(b))
        })
        .flat_map(|group| group.chunks(plan.max_batch));
    for chunk in chunks {
        let batch: Vec<&[u32]> = chunk.iter().map(|job| job.ids.as_slice()).collect();
        let max_tokens = chunk[0].max_tokens;
        let mut broken = vec![false; chunk.len()];
        let mut cached = 0;
        let prefix = plan.prefix.as_ref().filter(|_| chunk[0].resumes);
        let mut load = |buffers: &mut [Tensor<f32>]| {
            cached = prefix.map_or(0, |prefix| load_blocks(prefix, plan, batch[0], buffers));
            cached
        };
        let mut save = |buffers: &[Tensor<f32>]| {
            if let Some(prefix) = prefix {
                save_blocks(prefix, plan, batch[0], buffers);
            }
        };
        let resume = prefix.map(|_| Resume {
            load: &mut load,
            save: &mut save,
        });
        match model.with_session(|session| {
            generate(session, plan, &batch, max_tokens, resume, |row, logits| {
                broken[row] |= logits.iter().any(|x| x.is_nan());
                argmax(logits)
            })
        }) {
            Ok(generated) => {
                for ((job, (tokens, stopped)), broken) in chunk.iter().zip(generated).zip(broken) {
                    answers[job.index] = Some(if broken {
                        Err("the model's logits are not numbers (NaN)".into())
                    } else {
                        answer_of(tokenizer, job.ids.len(), cached, &tokens, stopped)
                            .map_err(|e| format!("{e:#}"))
                    });
                }
            }
            Err(e) => {
                let reason = format!("{e:#}");
                for job in chunk {
                    answers[job.index] = Some(Err(reason.clone()));
                }
            }
        }
    }
    answers
        .into_iter()
        .map(|a| a.unwrap_or_else(|| Err("not answered".into())))
        .collect()
}

fn encode(tokenizer: &Tokenizer, plan: &Plan, prompt: &str) -> anyhow::Result<Vec<u32>> {
    let encoding = tokenizer
        .encode_fast(prompt, true)
        .map_err(|e| anyhow!("{e}"))?;
    let ids = encoding.get_ids().to_vec();
    if ids.is_empty() {
        bail!("the prompt has no tokens");
    }
    if let Some(context) = plan.context.filter(|context| ids.len() > *context) {
        bail!(
            "the prompt has {} tokens; the model takes {context} at most",
            ids.len()
        );
    }
    Ok(ids)
}

fn answer_of(
    tokenizer: &Tokenizer,
    prompt_tokens: usize,
    cached: usize,
    tokens: &[u32],
    stopped: bool,
) -> anyhow::Result<Value> {
    let content = tokenizer.decode(tokens, true).map_err(|e| anyhow!("{e}"))?;
    Ok(json!({
        "content": content,
        "stop": true,
        "stop_type": if stopped { "eos" } else { "limit" },
        "tokens_evaluated": prompt_tokens,
        "tokens_cached": cached,
        "timings": {
            "cache_n": cached,
            "prompt_n": prompt_tokens - cached,
            "predicted_n": tokens.len(),
        },
    }))
}

/// Binds one buffer with room for `tokens` tokens to both sides of each cache, so
/// that the model adds to it in place instead of copying all of it for each token.
/// Keeps what the caches held in `buffers` so far.
fn share_caches(
    binding: &mut IoBinding,
    buffers: &mut Vec<Tensor<f32>>,
    plan: &Plan,
    rows: usize,
    tokens: usize,
) -> ort::Result<()> {
    let mut old = std::mem::take(buffers).into_iter();
    for cache in &plan.caches {
        let shape = [rows, cache.heads, tokens, cache.dim];
        let mut buffer = Tensor::<f32>::new(&Allocator::default(), shape)?;
        let (_, values) = buffer.extract_tensor_mut();
        values.fill(0.0);
        if let Some(old) = old.next() {
            let (_, old) = old.extract_tensor();
            let old_size = old.len() / (rows * cache.heads);
            let heads = values.chunks_mut(tokens * cache.dim);
            for (values, old) in heads.zip(old.chunks(old_size)) {
                values[..old.len()].copy_from_slice(old);
            }
        }
        binding.bind_input(&cache.input, &buffer)?;
        binding.bind_output(&cache.output, &mut buffer)?;
        buffers.push(buffer);
    }
    Ok(())
}

/// The values of the given block of a single prompt's shared caches, by cache and head.
fn block_parts<'a>(
    plan: &'a Plan,
    buffers: &'a [Tensor<f32>],
    block: usize,
) -> impl Iterator<Item = &'a [f32]> {
    let caches = plan.caches.iter().zip(buffers);
    caches.flat_map(move |(cache, buffer)| {
        let (_, buffer) = buffer.extract_tensor();
        let size = BLOCK * cache.dim;
        let heads = buffer.chunks(buffer.len() / cache.heads);
        heads.map(move |head| &head[block * size..][..size])
    })
}

fn read_block(plan: &Plan, buffers: &[Tensor<f32>], block: usize) -> Vec<f32> {
    block_parts(plan, buffers, block)
        .flatten()
        .copied()
        .collect()
}

/// Puts back what [`read_block`] returned.
fn write_block(plan: &Plan, buffers: &mut [Tensor<f32>], block: usize, mut values: &[f32]) {
    for (cache, buffer) in plan.caches.iter().zip(buffers) {
        let (_, buffer) = buffer.extract_tensor_mut();
        let size = BLOCK * cache.dim;
        for head in buffer.chunks_mut(buffer.len() / cache.heads) {
            let (part, rest) = values.split_at(size);
            head[block * size..][..size].copy_from_slice(part);
            values = rest;
        }
    }
}

/// What the stored values depend on besides the model's files.
fn layout_of(plan: &Plan) -> String {
    let caches = plan.caches.iter();
    caches
        .map(|c| format!("{} {} {}\n", c.input, c.heads, c.dim))
        .collect()
}

/// Fills the caches with the prompt's first blocks as far as they are stored and
/// returns how many tokens that are, leaving at least [`MIN_COMPUTED`].
fn load_blocks(
    prefix: &PrefixCache,
    plan: &Plan,
    prompt: &[u32],
    buffers: &mut [Tensor<f32>],
) -> usize {
    let size = BLOCK * plan.caches.iter().map(|c| c.heads * c.dim).sum::<usize>();
    let keys = prefix.keys(&prompt[..prompt.len().saturating_sub(MIN_COMPUTED)]);
    let stored = keys.iter().map_while(|key| prefix.read(key, size));
    let mut loaded = 0;
    for (block, values) in stored.enumerate() {
        write_block(plan, buffers, block, &values);
        loaded += BLOCK;
    }
    loaded
}

/// Stores the full blocks of `prompt`, the first one last, see [`PrefixCache::write`].
/// Stops before values that are not finite: quantized layers can turn these into
/// finite logits, and what follows was computed from them.
fn save_blocks(prefix: &PrefixCache, plan: &Plan, prompt: &[u32], buffers: &[Tensor<f32>]) {
    let keys = prefix.keys(prompt);
    let finite = (0..keys.len())
        .take_while(|block| {
            let mut values = block_parts(plan, buffers, *block).flatten();
            values.all(|x| x.is_finite())
        })
        .count();
    for (block, key) in keys[..finite].iter().enumerate().rev() {
        prefix.write(key, || read_block(plan, buffers, block));
    }
}

/// Continues each prompt by up to `max_tokens` tokens, all in one batch padded on
/// the left to the longest prompt; true where a stop token ended it. `pick` gets
/// the row and its logits and returns the next token. With 0 tokens, the prompt is
/// only read. `resume` needs shared caches and a single prompt.
fn generate(
    session: &mut Session,
    plan: &Plan,
    prompts: &[&[u32]],
    max_tokens: usize,
    mut resume: Option<Resume>,
    mut pick: impl FnMut(usize, &[f32]) -> u32,
) -> anyhow::Result<Vec<(Vec<u32>, bool)>> {
    let failed = |e: ort::Error| anyhow!("{e}");
    let rows = prompts.len();
    let width = prompts.iter().map(|p| p.len()).max().unwrap_or(0);
    let pad = i64::from(plan.eos.first().copied().unwrap_or(0));
    // The last token is not read again.
    let most = width.saturating_add(max_tokens.saturating_sub(1));
    let (mut room, mut buffers) = (0, Vec::new());
    let mut shared = match plan.shares {
        true => Some(session.create_binding().map_err(failed)?),
        false => None,
    };
    let copied = match plan.shares {
        true => &[][..],
        false => &plan.caches[..],
    };
    // Errors are returned anyway, and `sharing_is_harmless` expects one of most models.
    let mut quiet = RunOptions::new().map_err(failed)?;
    quiet.set_log_level(LogLevel::Fatal).map_err(failed)?;
    let mut past = copied
        .iter()
        .map(|c| {
            // A merged export's first step ignores the cache, which may not be empty.
            let shape = vec![rows, c.heads, usize::from(plan.branch), c.dim];
            let zeros = vec![0.0; shape.iter().product()];
            Tensor::<f32>::from_array((shape, zeros)).map(Tensor::into_dyn)
        })
        .collect::<Result<Vec<DynValue>, _>>()
        .map_err(failed)?;
    let (mut ids, mut positions, mut mask) = (Vec::new(), Vec::new(), Vec::new());
    for prompt in prompts {
        let gap = width - prompt.len();
        ids.extend(std::iter::repeat_n(pad, gap).chain(prompt.iter().map(|&t| i64::from(t))));
        // Padding gets position 1, as transformers gives it.
        positions.extend(std::iter::repeat_n(1, gap).chain(0..prompt.len() as i64));
        mask.push([vec![0; gap], vec![1; prompt.len()]].concat());
    }
    let mut lengths: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    let mut tokens = vec![Vec::new(); rows];
    let mut stopped: Vec<Option<bool>> = vec![None; rows];
    let mut step = width;
    if let (Some(binding), Some(resume)) = (&mut shared, &mut resume) {
        room = most.min(width + CACHE_STEP);
        share_caches(binding, &mut buffers, plan, rows, room).map_err(failed)?;
        let loaded = (resume.load)(&mut buffers);
        ids.drain(..loaded);
        positions.drain(..loaded);
        step -= loaded;
    }
    let mut finite = true;
    for _ in 0..max_tokens.max(1) {
        let seen = mask[0].len();
        let int = |values: Vec<i64>, columns: usize| {
            Tensor::from_array(([rows, columns], values))
                .map(Tensor::into_dyn)
                .map_err(failed)
        };
        let mut inputs: Vec<(&str, DynValue)> = vec![("input_ids", int(ids, step)?)];
        if plan.mask {
            inputs.push(("attention_mask", int(mask.concat(), seen)?));
        }
        if plan.positions {
            inputs.push(("position_ids", int(positions, step)?));
        }
        if plan.branch {
            let cached = Tensor::from_array(([1], vec![seen > step])).map_err(failed)?;
            inputs.push(("use_cache_branch", cached.into_dyn()));
        }
        let mut outputs = match &mut shared {
            Some(binding) => {
                if seen > room {
                    room = most.min(seen + CACHE_STEP);
                    share_caches(binding, &mut buffers, plan, rows, room).map_err(failed)?;
                }
                for (name, value) in &inputs {
                    binding.bind_input(*name, value).map_err(failed)?;
                }
                // Bound anew, as its shape changes after the prompt.
                binding
                    .bind_output_to_device("logits", &MemoryInfo::default())
                    .map_err(failed)?;
                session.run_binding_with_options(binding, &quiet)
            }
            None => {
                inputs.extend(copied.iter().map(|c| c.input.as_str()).zip(past));
                session.run(inputs)
            }
        }
        .map_err(failed)?;
        let (shape, logits) = outputs["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("output 'logits': {e}"))?;
        let vocab = shape.last().map_or(0, |v| *v as usize);
        // Some exports return the logits of the last token only.
        let columns = if logits.len() == rows * vocab {
            1
        } else {
            step
        };
        if vocab == 0 || logits.len() != rows * columns * vocab {
            bail!("output 'logits' has shape {shape:?} for {rows} prompts of {step} tokens");
        }
        finite &= resume.is_none() || logits.iter().all(|x| x.is_finite());
        if max_tokens == 0 {
            break;
        }
        for row in 0..rows {
            if stopped[row].is_some() {
                continue;
            }
            let end = (row + 1) * columns * vocab;
            let next = pick(row, &logits[end - vocab..end][..vocab.min(plan.vocab)]);
            if plan.eos.contains(&next) {
                stopped[row] = Some(true);
            } else {
                tokens[row].push(next);
                if plan.context.is_some_and(|context| lengths[row] >= context) {
                    stopped[row] = Some(false);
                }
            }
        }
        past = copied
            .iter()
            .map(|c| {
                outputs
                    .remove(&c.output)
                    .ok_or_else(|| anyhow!("no output '{}'", c.output))
            })
            .collect::<anyhow::Result<_>>()?;
        if stopped.iter().all(Option::is_some) {
            break;
        }
        ids = (0..rows)
            .map(|row| {
                tokens[row]
                    .last()
                    .filter(|_| stopped[row].is_none())
                    .map_or(pad, |t| i64::from(*t))
            })
            .collect();
        positions = lengths.iter().map(|l| *l as i64).collect();
        lengths.iter_mut().for_each(|l| *l += 1);
        mask.iter_mut().for_each(|m| m.push(1));
        step = 1;
    }
    if let Some(resume) = resume.filter(|_| plan.shares && finite) {
        (resume.save)(&buffers);
    }
    Ok(tokens
        .into_iter()
        .zip(stopped)
        .map(|(tokens, stopped)| (tokens, stopped.unwrap_or(false)))
        .collect())
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in logits.iter().enumerate() {
        if *x > logits[best] {
            best = i;
        }
    }
    best as u32
}

#[async_trait]
impl MessagePublisher for OnnxGeneratePublisher {
    async fn send_batch(
        &self,
        messages: Vec<CanonicalMessage>,
    ) -> Result<SentBatch, PublisherError> {
        if messages.is_empty() {
            return Ok(SentBatch::Ack);
        }
        let answers = self.answer(&messages).await;
        Ok(crate::sent_batch(messages, answers))
    }

    async fn lookup_each(
        &self,
        requests: &[CanonicalMessage],
    ) -> Option<Vec<Result<Option<Value>, PublisherError>>> {
        let answers = self.answer(requests).await;
        Some(answers.into_iter().map(|a| a.map(Some)).collect())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl std::fmt::Debug for OnnxGeneratePublisher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxGeneratePublisher")
            .field("model", &model_name(&self.model))
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn opened(file: &str, max_batch: usize) -> OnnxGeneratePublisher {
        opened_with(file, max_batch, None).await
    }

    async fn opened_with(
        file: &str,
        max_batch: usize,
        slot_save_path: Option<String>,
    ) -> OnnxGeneratePublisher {
        let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_decoder");
        OnnxGeneratePublisher::new(GenerateConfig {
            model: format!("{folder}/{file}"),
            tokenizer: Some(format!("{folder}/tokenizer.json")),
            input: None,
            n_predict: None,
            slot_save_path,
            cache_prompt: None,
            cache_disk: None,
            max_batch: Some(max_batch),
            threads: None,
            device: OnnxDevice::Cpu,
        })
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn only_group_query_attention_shares_its_cache() {
        for (file, shares) in [("int4.onnx", true), ("model.onnx", false)] {
            assert_eq!(opened(file, 8).await.plan.shares, shares, "{file}");
        }
    }

    #[tokio::test]
    async fn a_prompt_resumes_from_a_stored_block() {
        let opened = opened("int4.onnx", 8).await;
        let resumes = opened
            .model
            .with_session(|session| resuming_is_harmless(session, &opened.plan));
        assert!(resumes.unwrap());
    }

    /// Tokens and logits of one prompt, and how many of its tokens were loaded.
    /// `pick` may replace the likeliest token.
    fn run(
        opened: &OnnxGeneratePublisher,
        cached: bool,
        prompt: &[u32],
        max_tokens: usize,
        mut pick: impl FnMut(u32) -> u32,
    ) -> (Vec<u32>, Vec<f32>, usize) {
        let plan = &opened.plan;
        let prefix = plan.prefix.as_ref().unwrap();
        let (mut loaded, mut seen) = (0, Vec::new());
        let resume = Resume {
            load: &mut |buffers| {
                loaded = load_blocks(prefix, plan, prompt, buffers);
                loaded
            },
            save: &mut |buffers| save_blocks(prefix, plan, prompt, buffers),
        };
        let resume = cached.then_some(resume);
        let generated = opened.model.with_session(|session| {
            generate(session, plan, &[prompt], max_tokens, resume, |_, logits| {
                seen.extend_from_slice(logits);
                pick(argmax(logits))
            })
        });
        (generated.unwrap().remove(0).0, seen, loaded)
    }

    fn blocks_folder(name: &str) -> std::path::PathBuf {
        let name = format!("mqb_blocks_{name}_{}", std::process::id());
        let folder = std::env::temp_dir().join(name);
        let _ = std::fs::remove_dir_all(&folder);
        folder
    }

    #[tokio::test]
    async fn stored_prefixes_keep_tokens_and_logits() {
        let folder = blocks_folder("same");
        let path = Some(folder.to_string_lossy().into_owned());
        let opened = opened_with("int4.onnx", 8, path).await;
        let long: Vec<u32> = (0..19).map(|i| 1 + i * i % 7).collect();
        let mut differs = long.clone();
        differs[6] = 1 + differs[6] % 7;
        // Shares two blocks, then one, with `long`, whose other blocks stay out of use.
        let cases: [(&[u32], usize); 6] = [
            (&long[..10], 0),
            (&long[..10], 8),
            (&long[..9], 4),
            (&long, 8),
            (&differs, 4),
            (&long[..3], 0),
        ];
        for (prompt, expected) in cases {
            // 40 tokens make the caches grow beyond `CACHE_STEP`.
            for (turn, max_tokens) in [40, 40].into_iter().enumerate() {
                let next = |t: u32| 1 + t % 7;
                let (tokens, logits, ..) = run(&opened, false, prompt, max_tokens, next);
                let (warm, warm_logits, loaded) = run(&opened, true, prompt, max_tokens, next);
                assert_eq!(tokens, warm, "{prompt:?}");
                assert!(same_logits(&logits, &warm_logits), "{prompt:?}");
                match turn {
                    0 => assert_eq!(loaded, expected, "{prompt:?}"),
                    _ => assert_eq!(loaded, (prompt.len() - MIN_COMPUTED) / BLOCK * BLOCK),
                }
            }
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[tokio::test]
    async fn an_answer_is_stored_once_it_is_part_of_a_prompt() {
        let folder = blocks_folder("turn");
        let path = Some(folder.to_string_lossy().into_owned());
        let opened = opened_with("int4.onnx", 8, path).await;
        let prompt = [1, 5, 3, 2, 6, 4];
        let (answer, ..) = run(&opened, true, &prompt, 6, |t| 1 + t % 7);
        let next = [&prompt[..], &answer, &[5, 5]].concat();
        assert_eq!(run(&opened, true, &next, 1, |t| t).2, 4);
        assert_eq!(run(&opened, true, &next, 1, |t| t).2, 12);
        // Reading the prompt only leaves its blocks as well.
        let prompt = [7, 5, 3, 2, 6, 4];
        let (tokens, logits, _) = run(&opened, true, &prompt, 0, |t| t);
        assert!(tokens.is_empty() && logits.is_empty());
        assert_eq!(run(&opened, true, &prompt, 1, |t| t).2, 4);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[tokio::test]
    async fn stored_values_are_what_the_model_resumes_from() {
        let opened = opened("int4.onnx", 8).await;
        // The test model looks two tokens back, here into the block.
        let prompt = [1, 3, 5, 7, 2];
        let logits = |resume| {
            opened
                .model
                .with_session(|session| first_logits(session, &opened.plan, &[&prompt], resume))
                .unwrap()
        };
        let zeros = Resume {
            load: &mut |_| BLOCK,
            save: &mut |_| {},
        };
        assert!(!same_logits(&logits(None), &logits(Some(zeros))));
    }

    #[tokio::test]
    async fn nothing_is_stored_from_a_block_that_is_not_finite_on() {
        let folder = blocks_folder("nan");
        let path = Some(folder.to_string_lossy().into_owned());
        let opened = opened_with("int4.onnx", 8, path).await;
        let (plan, prefix) = (&opened.plan, opened.plan.prefix.as_ref().unwrap());
        let prompt: Vec<u32> = (0..13).map(|i| 1 + i % 7).collect();
        // The quantized layers hide the NaN, so the logits do not show it.
        let resume = Resume {
            load: &mut |_| 0,
            save: &mut |buffers| {
                let mut broken = Vec::new();
                for buffer in buffers {
                    let (shape, values) = buffer.extract_tensor();
                    let mut values = values.to_vec();
                    values[BLOCK * shape[3] as usize] = f32::NAN;
                    broken.push(Tensor::from_array((shape.to_vec(), values)).unwrap());
                }
                save_blocks(prefix, plan, &prompt, &broken);
            },
        };
        let seen = opened
            .model
            .with_session(|session| first_logits(session, plan, &[&prompt], Some(resume)));
        assert!(!seen.unwrap().is_empty());
        let stored = prefix.keys(&prompt);
        let stored = stored.iter().map(|key| prefix.read(key, 128).is_some());
        assert_eq!(stored.collect::<Vec<_>>(), [true, false, false]);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_request_is_one_to_llama_cpp_or_refused() {
        let defaults = Request {
            prompt: String::new(),
            n_predict: 7,
            cache_prompt: true,
        };
        let read = |request: Value| {
            request_of(request.to_string().as_bytes(), &defaults)
                .map(|r| (r.prompt, r.n_predict, r.cache_prompt))
                .map_err(|e| format!("{e:#}"))
        };
        let plain = Ok(("x".to_string(), 7, true));
        assert_eq!(read(json!({ "prompt": "x" })), plain);
        let idle = json!({
            "prompt": "x", "temperature": 0, "top_k": 40, "top_p": 0.95, "min_p": 0.05,
            "seed": 1, "stream": false, "stop": [], "return_tokens": false, "id_slot": -1,
            "n_cache_reuse": 0, "grammar": null, "n_predict": null
        });
        assert_eq!(read(idle), plain);
        let own = json!({ "prompt": "x", "n_predict": -1, "cache_prompt": false });
        assert_eq!(read(own), Ok(("x".to_string(), -1, false)));
        for (field, value) in [
            ("prompt", json!([1, 2])),
            ("n_predict", json!(-2)),
            ("n_predict", json!(1.5)),
            ("cache_prompt", json!("yes")),
            ("temperature", json!(0.8)),
            ("stream", json!(true)),
            ("stop", json!(["\n"])),
            ("return_tokens", json!(true)),
            ("id_slot", json!(0)),
            ("n_cache_reuse", json!(256)),
            ("grammar", json!("root")),
        ] {
            let mut request = json!({ "prompt": "x" });
            request[field] = value;
            let error = read(request).unwrap_err();
            assert!(error.contains(&format!("`{field}`")), "{error}");
        }
        assert!(read(json!({})).unwrap_err().contains("`prompt`"));
        assert!(read(json!("x")).unwrap_err().contains("JSON object"));
    }

    #[tokio::test]
    async fn shared_caches_give_the_answers_of_copied_ones() {
        let opened = opened("int4.onnx", 8).await;
        let mut plan = Plan {
            eos: opened.plan.eos.clone(),
            ..plan_for(&opened.model, 8, None).unwrap()
        };
        let prompts: [&[u32]; 3] = [&[1, 5, 3], &[1, 2, 3], &[4, 2, 6]];
        for (max_tokens, context) in [(1, None), (8, Some(5)), (usize::MAX, None)] {
            plan.context = context;
            let mut answers = |shares| {
                plan.shares = shares;
                opened.model.with_session(|session| {
                    generate(session, &plan, &prompts, max_tokens, None, |_, logits| {
                        argmax(logits)
                    })
                })
            };
            assert_eq!(answers(true).unwrap(), answers(false).unwrap());
        }
        // Long enough for the cache to grow; the model knows 128 positions.
        let mut answers = |shares| {
            plan.shares = shares;
            let mut turn = [0; 3];
            opened.model.with_session(|session| {
                generate(session, &plan, &prompts, 120, None, |row, logits| {
                    turn[row] += 1;
                    1 + (argmax(logits) + turn[row]) % 5
                })
            })
        };
        let shared = answers(true).unwrap();
        assert_eq!(shared, answers(false).unwrap());
        assert!(shared.iter().all(|(tokens, _)| tokens.len() == 120));
    }
}
