//  mq-bridge-onnx
//  © Copyright 2026, by Marco Mengelkoch
//  Licensed under MIT OR Apache-2.0, see LICENSE file for more details
//  git clone https://github.com/marcomq/mq-bridge-onnx

//! Task `generate`: a prompt to its continuation by a decoder-only language model
//! exported with its KV cache, as optimum and onnx-community export them. The
//! tokens are picked greedily, one model call each, and the cache lives only for
//! the message's own generation.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, anyhow, bail};
use async_trait::async_trait;
use ort::logging::LogLevel;
use ort::memory::{Allocator, MemoryInfo};
use ort::session::{IoBinding, RunOptions, Session};
use ort::value::{DynValue, Tensor, TensorElementType, ValueType};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

use crate::config::{GenerateConfig, OnnxDevice};
use crate::runtime::{self as onnx, OnnxModel};
use crate::{model_name, scoring};
use mq_bridge::CanonicalMessage;
use mq_bridge::SentBatch;
use mq_bridge::errors::PublisherError;
use mq_bridge::support::interpolation::CompiledTemplate;
use mq_bridge::traits::MessagePublisher;

const DEFAULT_MAX_TOKENS: usize = 256;
const DEFAULT_MAX_BATCH: usize = 8;
/// Largest change of a logit by padding or sharing, relative to the largest logit.
const TOLERANCE: f32 = 1e-3;
/// How many tokens a shared cache grows by: never for the default `max_tokens`, as
/// growing takes extra memory. The test model is too short for more than a few.
const CACHE_STEP: usize = if cfg!(test) { 16 } else { DEFAULT_MAX_TOKENS };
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
    max_tokens: usize,
    /// Most prompts generated together.
    max_batch: usize,
    /// Pads prompts of a batch on the left to the longest; else they are of one length.
    pads: bool,
    /// The model adds to the cache in place, see [`share_caches`].
    shares: bool,
}

pub(crate) struct OnnxGeneratePublisher {
    model: Arc<OnnxModel>,
    tokenizer: Arc<Tokenizer>,
    plan: Arc<Plan>,
    input: CompiledTemplate,
}

impl OnnxGeneratePublisher {
    pub(crate) async fn new(config: GenerateConfig) -> anyhow::Result<Self> {
        let input = CompiledTemplate::compile(&config.input, None).context("input")?;
        let max_tokens = config.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS).max(1);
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
        if eos.is_empty() {
            tracing::warn!(
                model = %config.model,
                "no `eos_token_id` in generation_config.json, config.json or genai_config.json; generation stops at `max_tokens`"
            );
        }
        let on_cpu = config.device == OnnxDevice::Cpu;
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
                    ..plan_for(model, max_tokens, max_batch, head_dim)?
                };
                let prompts = vec![&[0][..]; max_batch];
                model.with_session(|session| {
                    generate(session, &plan, &prompts, 1, |_, logits| argmax(logits))?;
                    plan.shares = on_cpu
                        && plan.mask
                        && !plan.branch
                        && sharing_is_harmless(session, &mut plan).unwrap_or(false);
                    plan.pads = max_batch > 1
                        && plan.mask
                        && plan.positions
                        && padding_is_harmless(session, &plan).unwrap_or(false);
                    Ok(())
                })?;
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
        })
    }

    async fn answer(&self, messages: &[CanonicalMessage]) -> Vec<Result<Value, PublisherError>> {
        let prompts: Vec<String> = messages
            .iter()
            .map(|m| String::from_utf8_lossy(&self.input.render(Some(m))).into_owned())
            .collect();
        let count = prompts.len();
        let tokenizer = self.tokenizer.clone();
        let plan = self.plan.clone();
        let answered = onnx::infer(self.model.clone(), move |model| {
            Ok(answer_all(model, &tokenizer, &plan, &prompts))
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
    let context = config
        .as_ref()
        .and_then(|c| size(&c["max_position_embeddings"]))
        .or_else(|| genai.as_ref().and_then(|c| size(&c["context_length"])));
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
fn plan_for(
    model: &OnnxModel,
    max_tokens: usize,
    max_batch: usize,
    head_dim: Option<usize>,
) -> anyhow::Result<Plan> {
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
        max_tokens,
        max_batch,
        pads: false,
        shares: false,
    })
}

/// Whether prompts get the same logits alone as padded next to a longer one, for
/// their first two tokens. Some exports count padding. Kernels that quantize
/// activations can turn its rounding differences, which depend on the CPU, into
/// large ones; a few tokens rarely show that, 64 did in each of 40 random prompts.
fn padding_is_harmless(session: &mut Session, plan: &Plan) -> anyhow::Result<bool> {
    // Spread over the vocabulary; the odd gap is no multiple of a SIMD width.
    let vocab = plan.vocab.clamp(2, 1 << 20) as u32;
    let long: Vec<u32> = (0..73).map(|i| 1 + i * 7919 % (vocab - 1)).collect();
    for (prompt, longer) in [(&long[..3], &long[..12]), (&long[..64], &long[..])] {
        let alone = first_logits(session, plan, &[prompt])?;
        let padded = first_logits(session, plan, &[prompt, longer])?;
        if !same_logits(&alone, &padded) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the model works with shared caches and gives the same logits. Only
/// GroupQueryAttention does; others return a longer cache than they were given.
fn sharing_is_harmless(session: &mut Session, plan: &mut Plan) -> anyhow::Result<bool> {
    let prompt = [0, 1, 0];
    let copied = first_logits(session, plan, &[&prompt])?;
    plan.shares = true;
    let shared = first_logits(session, plan, &[&prompt])?;
    Ok(same_logits(&copied, &shared))
}

/// The first prompt's logits for its first two tokens.
fn first_logits(
    session: &mut Session,
    plan: &Plan,
    prompts: &[&[u32]],
) -> anyhow::Result<Vec<f32>> {
    // A stop token would end the generation before the cache is used.
    let vocab = plan.vocab.clamp(2, 1 << 20) as u32;
    let next = (1..vocab).find(|t| !plan.eos.contains(t)).unwrap_or(0);
    let mut seen = Vec::new();
    generate(session, plan, prompts, 2, |row, logits| {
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

/// One answer per prompt. Prompts run `max_batch` at a time, shortest first so a
/// batch pads little; a failed batch fails only its own prompts.
fn answer_all(
    model: &OnnxModel,
    tokenizer: &Tokenizer,
    plan: &Plan,
    prompts: &[String],
) -> Vec<Result<Value, String>> {
    let mut answers: Vec<Option<Result<Value, String>>> = prompts.iter().map(|_| None).collect();
    let mut ready = Vec::with_capacity(prompts.len());
    for (index, prompt) in prompts.iter().enumerate() {
        match encode(tokenizer, plan, prompt) {
            Ok(ids) => ready.push((index, ids)),
            Err(e) => answers[index] = Some(Err(format!("{e:#}"))),
        }
    }
    ready.sort_by_key(|(_, ids)| ids.len());
    // Padding and rows that go on must not take a batch past the context length.
    let fits = |len: usize| {
        plan.context
            .is_none_or(|context| len.saturating_add(plan.max_tokens) <= context)
    };
    let chunks = ready
        .chunk_by(|(_, a), (_, b)| a.len() == b.len() || plan.pads && fits(b.len()))
        .flat_map(|group| group.chunks(plan.max_batch));
    for chunk in chunks {
        let batch: Vec<&[u32]> = chunk.iter().map(|(_, ids)| ids.as_slice()).collect();
        let mut broken = vec![false; chunk.len()];
        match model.with_session(|session| {
            generate(session, plan, &batch, plan.max_tokens, |row, logits| {
                broken[row] |= logits.iter().any(|x| x.is_nan());
                argmax(logits)
            })
        }) {
            Ok(generated) => {
                for (((index, ids), (tokens, stopped)), broken) in
                    chunk.iter().zip(generated).zip(broken)
                {
                    answers[*index] = Some(if broken {
                        Err("the model's logits are not numbers (NaN)".into())
                    } else {
                        answer_of(tokenizer, ids.len(), &tokens, stopped)
                            .map_err(|e| format!("{e:#}"))
                    });
                }
            }
            Err(e) => {
                let reason = format!("{e:#}");
                for (index, _) in chunk {
                    answers[*index] = Some(Err(reason.clone()));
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
    tokens: &[u32],
    stopped: bool,
) -> anyhow::Result<Value> {
    let text = tokenizer.decode(tokens, true).map_err(|e| anyhow!("{e}"))?;
    Ok(json!({
        "text": text,
        "prompt_tokens": prompt_tokens,
        "tokens": tokens.len(),
        "finish_reason": if stopped { "stop" } else { "length" },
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

/// Continues each prompt by up to `max_tokens` tokens, all in one batch padded on
/// the left to the longest prompt; true where a stop token ended it. `pick` gets
/// the row and its logits and returns the next token.
fn generate(
    session: &mut Session,
    plan: &Plan,
    prompts: &[&[u32]],
    max_tokens: usize,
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
    for _ in 0..max_tokens {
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
        let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_decoder");
        OnnxGeneratePublisher::new(GenerateConfig {
            model: format!("{folder}/{file}"),
            tokenizer: Some(format!("{folder}/tokenizer.json")),
            input: "${payload}".into(),
            max_tokens: None,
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
    async fn shared_caches_give_the_answers_of_copied_ones() {
        let opened = opened("int4.onnx", 8).await;
        let mut plan = Plan {
            eos: opened.plan.eos.clone(),
            ..plan_for(&opened.model, 8, 8, None).unwrap()
        };
        let prompts: [&[u32]; 3] = [&[1, 5, 3], &[1, 2, 3], &[4, 2, 6]];
        for (max_tokens, context) in [(1, None), (8, Some(5)), (usize::MAX, None)] {
            plan.context = context;
            let mut answers = |shares| {
                plan.shares = shares;
                opened.model.with_session(|session| {
                    generate(session, &plan, &prompts, max_tokens, |_, logits| {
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
                generate(session, &plan, &prompts, 120, |row, logits| {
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
