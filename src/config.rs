//  mq-bridge-onnx
//  © Copyright 2026, by Marco Mengelkoch
//  Licensed under MIT OR Apache-2.0, see LICENSE file for more details
//  git clone https://github.com/marcomq/mq-bridge-onnx

use std::collections::BTreeMap;

use anyhow::bail;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The `onnx` endpoint: runs a local ONNX model on every message.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[schemars(title = "ONNX model")]
#[serde(deny_unknown_fields)]
pub struct OnnxConfig {
    /// What the model answers with; the `embeddings` in `onnx+embeddings://`.
    #[schemars(extend("x-mqb-uri" = "subscheme"))]
    pub task: OnnxTask,
    /// Path of the `.onnx` model file, e.g. `/models/all-MiniLM-L6-v2/model.onnx`;
    /// for transcribe, the model's folder.
    #[schemars(extend("x-mqb-uri" = "filepath"))]
    pub model: String,
    /// Embeddings and generate: template of the text to embed or the prompt, e.g. `${payload:body}`.
    /// Without it, generate takes messages like requests to llama.cpp's `/completion`.
    pub input: Option<String>,
    /// Embeddings and generate: path of `tokenizer.json`. Defaults to the one next to the model.
    pub tokenizer: Option<String>,
    /// Embeddings: templates of numbers appended to the vector as given; missing = null.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub numbers: Vec<String>,
    /// Embeddings: tokens per text; longer texts are cut. Defaults to 128. Memory grows with its square.
    pub max_len: Option<usize>,
    /// Generate: most tokens generated per message; -1 for up to the model's context
    /// length, 0 to only read the prompt. Defaults to 256.
    pub n_predict: Option<i64>,
    /// Generate: folder that keeps the KV cache, so that known beginnings of prompts
    /// are not computed again. Only for CPU models with GroupQueryAttention.
    pub slot_save_path: Option<String>,
    /// Generate: whether prompts use `slot_save_path`. Defaults to true.
    pub cache_prompt: Option<bool>,
    /// Generate: most MiB kept in `slot_save_path`. Defaults to 1024.
    pub cache_disk: Option<u64>,
    /// Embeddings and tensor `vector`: how token vectors become one vector. Defaults to mean.
    pub pooling: Option<OnnxPooling>,
    /// Embeddings and tensor `vector`: scale each vector to length 1, before `numbers` are appended. Defaults to true.
    pub normalize: Option<bool>,
    /// Score: template of each feature in model order, e.g. `${payload:orders_30d}`; missing = NaN.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub features: Vec<String>,
    /// Score and tensor: model outputs in the response. Defaults to all of them.
    pub outputs: Option<Vec<String>>,
    /// Score and tensor: model input the features or tensors go to. Defaults to the only one.
    pub input_name: Option<String>,
    /// Tensor: where each model input comes from, by input name; instead of `input_name`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, OnnxInput>,
    /// Tensor: answer with this output as one flat vector instead of an object of outputs.
    pub vector: Option<String>,
    /// Messages per inference call. Defaults to 32 for embeddings and tensor, 256 for score, 8 for generate.
    pub max_batch: Option<usize>,
    /// CPU threads of one inference call. Defaults to 2.
    pub threads: Option<usize>,
    /// Where the model runs.
    #[serde(default)]
    pub device: OnnxDevice,
}

/// What the `onnx` endpoint answers with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum OnnxTask {
    /// Text, plus optional numbers, to a vector, like `openai_embeddings`.
    Embeddings,
    /// Numeric features to the model's outputs, e.g. a CatBoost, XGBoost or LightGBM export.
    Score,
    /// A tensor per message, as the `onnx` middleware decodes it, to the model's outputs.
    Tensor,
    /// Speech, as WAV or decoded by the `onnx` middleware, to text with Parakeet TDT. Feature `asr`.
    Transcribe,
    /// A prompt to its continuation by a decoder-only language model exported with
    /// its KV cache. Feature `generate`.
    Generate,
}

/// Where a model input of task `tensor` comes from: a tensor of the message, or a constant.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OnnxInput {
    /// The message's tensor of this name. Defaults to the input's name; a message
    /// with one unnamed tensor feeds the only input that takes one.
    pub from: Option<String>,
    /// A constant passed with every call instead, e.g. `16000` or `[0, 1]`, cast to the input's type.
    pub value: Option<Value>,
    /// Stack the message tensors along a new first dimension. Defaults to true;
    /// false passes the tensor whole, as for a state `[2, 1, 128]`, and needs `max_batch: 1`.
    pub batch: Option<bool>,
    /// The model output holding this input's next value, e.g. `stateN`. It is answered
    /// under this input's `from`, or its name, so the answer can go back as the next message.
    pub state: Option<String>,
    /// The shape of the zeros a message without this tensor starts from, e.g. `[2, 1, 128]`.
    /// Needs `state`; defaults to the input's shape when that has no free size.
    pub zeros: Option<Vec<usize>>,
}

/// How token vectors are pooled into one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum OnnxPooling {
    /// Average of the tokens, as sentence-transformers models expect.
    #[default]
    Mean,
    /// The first token, as BGE models expect.
    Cls,
}

/// Where an ONNX model runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum OnnxDevice {
    /// The CPU only, so memory stays predictable.
    #[default]
    Cpu,
    /// Whatever ONNX Runtime picks, e.g. CoreML on macOS; memory is then not predictable.
    Auto,
}

#[derive(Debug, Clone)]
pub(crate) struct EmbeddingsConfig {
    pub model: String,
    pub tokenizer: Option<String>,
    pub input: String,
    pub numbers: Vec<String>,
    pub max_len: Option<usize>,
    pub max_batch: Option<usize>,
    pub threads: Option<usize>,
    pub pooling: OnnxPooling,
    pub normalize: Option<bool>,
    pub device: OnnxDevice,
}

#[derive(Debug, Clone)]
pub(crate) struct ScoreConfig {
    pub model: String,
    pub features: Vec<String>,
    pub outputs: Option<Vec<String>>,
    pub input_name: Option<String>,
    pub max_batch: Option<usize>,
    pub threads: Option<usize>,
    pub device: OnnxDevice,
}

#[derive(Debug, Clone)]
pub(crate) struct TensorConfig {
    pub model: String,
    pub input_name: Option<String>,
    pub inputs: BTreeMap<String, OnnxInput>,
    pub outputs: Option<Vec<String>>,
    pub vector: Option<String>,
    pub pooling: Option<OnnxPooling>,
    pub normalize: Option<bool>,
    pub max_batch: Option<usize>,
    pub threads: Option<usize>,
    pub device: OnnxDevice,
}

#[cfg_attr(not(feature = "generate"), allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct GenerateConfig {
    pub model: String,
    pub tokenizer: Option<String>,
    pub input: Option<String>,
    pub n_predict: Option<i64>,
    pub slot_save_path: Option<String>,
    pub cache_prompt: Option<bool>,
    pub cache_disk: Option<u64>,
    pub max_batch: Option<usize>,
    pub threads: Option<usize>,
    pub device: OnnxDevice,
}

#[cfg_attr(not(feature = "asr"), allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct TranscribeConfig {
    pub model: String,
    pub threads: Option<usize>,
}

pub(crate) enum TaskConfig {
    Embeddings(EmbeddingsConfig),
    Score(ScoreConfig),
    Tensor(TensorConfig),
    #[cfg_attr(not(feature = "asr"), allow(dead_code))]
    Transcribe(TranscribeConfig),
    #[cfg_attr(not(feature = "generate"), allow(dead_code))]
    Generate(GenerateConfig),
}

impl OnnxConfig {
    /// Splits the flat configuration by task, refusing a field the task does not read.
    pub(crate) fn into_task(self) -> anyhow::Result<TaskConfig> {
        let foreign: &[(&str, bool)] = match self.task {
            OnnxTask::Embeddings => &[
                ("n_predict", self.n_predict.is_some()),
                ("cache_prompt", self.cache_prompt.is_some()),
                ("slot_save_path", self.slot_save_path.is_some()),
                ("cache_disk", self.cache_disk.is_some()),
                ("features", !self.features.is_empty()),
                ("outputs", self.outputs.is_some()),
                ("input_name", self.input_name.is_some()),
                ("inputs", !self.inputs.is_empty()),
                ("vector", self.vector.is_some()),
            ],
            OnnxTask::Score => &[
                ("n_predict", self.n_predict.is_some()),
                ("cache_prompt", self.cache_prompt.is_some()),
                ("slot_save_path", self.slot_save_path.is_some()),
                ("cache_disk", self.cache_disk.is_some()),
                ("inputs", !self.inputs.is_empty()),
                ("input", self.input.is_some()),
                ("tokenizer", self.tokenizer.is_some()),
                ("numbers", !self.numbers.is_empty()),
                ("max_len", self.max_len.is_some()),
                ("pooling", self.pooling.is_some()),
                ("normalize", self.normalize.is_some()),
                ("vector", self.vector.is_some()),
            ],
            OnnxTask::Tensor => &[
                ("n_predict", self.n_predict.is_some()),
                ("cache_prompt", self.cache_prompt.is_some()),
                ("slot_save_path", self.slot_save_path.is_some()),
                ("cache_disk", self.cache_disk.is_some()),
                ("input", self.input.is_some()),
                ("tokenizer", self.tokenizer.is_some()),
                ("numbers", !self.numbers.is_empty()),
                ("max_len", self.max_len.is_some()),
                ("features", !self.features.is_empty()),
            ],
            OnnxTask::Transcribe => &[
                ("n_predict", self.n_predict.is_some()),
                ("cache_prompt", self.cache_prompt.is_some()),
                ("slot_save_path", self.slot_save_path.is_some()),
                ("cache_disk", self.cache_disk.is_some()),
                ("input", self.input.is_some()),
                ("tokenizer", self.tokenizer.is_some()),
                ("numbers", !self.numbers.is_empty()),
                ("max_len", self.max_len.is_some()),
                ("pooling", self.pooling.is_some()),
                ("normalize", self.normalize.is_some()),
                ("features", !self.features.is_empty()),
                ("outputs", self.outputs.is_some()),
                ("input_name", self.input_name.is_some()),
                ("inputs", !self.inputs.is_empty()),
                ("vector", self.vector.is_some()),
                ("max_batch", self.max_batch.is_some()),
            ],
            OnnxTask::Generate => &[
                ("numbers", !self.numbers.is_empty()),
                ("max_len", self.max_len.is_some()),
                ("pooling", self.pooling.is_some()),
                ("normalize", self.normalize.is_some()),
                ("features", !self.features.is_empty()),
                ("outputs", self.outputs.is_some()),
                ("input_name", self.input_name.is_some()),
                ("inputs", !self.inputs.is_empty()),
                ("vector", self.vector.is_some()),
            ],
        };
        if let Some((field, _)) = foreign.iter().find(|(_, set)| *set) {
            let task = serde_json::to_value(self.task)?;
            bail!("`{field}` is not read by task {task}");
        }
        if self.task == OnnxTask::Tensor {
            if self.vector.is_some() && self.outputs.is_some() {
                bail!("give `vector` or `outputs`, not both");
            }
            if self.vector.is_none() && (self.pooling.is_some() || self.normalize.is_some()) {
                bail!(
                    "`pooling` and `normalize` shape the `vector` answer; name its output in `vector`"
                );
            }
            if self.input_name.is_some() && !self.inputs.is_empty() {
                bail!("give `input_name` or `inputs`, not both");
            }
            for (name, input) in &self.inputs {
                let message_only = [
                    input.from.is_some(),
                    input.batch.is_some(),
                    input.state.is_some(),
                    input.zeros.is_some(),
                ];
                if input.value.is_some() && message_only.contains(&true) {
                    bail!(
                        "`inputs.{name}` is a constant `value`; `from`, `batch`, `state` and `zeros` do not apply"
                    );
                }
            }
        }
        if self.task == OnnxTask::Transcribe && self.device != OnnxDevice::Cpu {
            bail!("task \"transcribe\" runs on the CPU only");
        }
        if self.n_predict.is_some_and(|n| n < -1) {
            bail!("`n_predict` must be -1, 0 or positive");
        }
        if self.cache_disk == Some(0) {
            bail!("`cache_disk` must be positive; leave out `slot_save_path` to store nothing");
        }
        if self.cache_disk.is_some() && self.slot_save_path.is_none() {
            bail!("`cache_disk` limits the folder `slot_save_path`, which is missing");
        }
        Ok(match self.task {
            OnnxTask::Embeddings => {
                let Some(input) = self.input else {
                    bail!("task \"embeddings\" needs `input`, the template of the text to embed");
                };
                TaskConfig::Embeddings(EmbeddingsConfig {
                    model: self.model,
                    tokenizer: self.tokenizer,
                    input,
                    numbers: self.numbers,
                    max_len: self.max_len,
                    max_batch: self.max_batch,
                    threads: self.threads,
                    pooling: self.pooling.unwrap_or_default(),
                    normalize: self.normalize,
                    device: self.device,
                })
            }
            OnnxTask::Tensor => TaskConfig::Tensor(TensorConfig {
                model: self.model,
                input_name: self.input_name,
                inputs: self.inputs,
                outputs: self.outputs,
                vector: self.vector,
                pooling: self.pooling,
                normalize: self.normalize,
                max_batch: self.max_batch,
                threads: self.threads,
                device: self.device,
            }),
            OnnxTask::Score => TaskConfig::Score(ScoreConfig {
                model: self.model,
                features: self.features,
                outputs: self.outputs,
                input_name: self.input_name,
                max_batch: self.max_batch,
                threads: self.threads,
                device: self.device,
            }),
            OnnxTask::Transcribe => TaskConfig::Transcribe(TranscribeConfig {
                model: self.model,
                threads: self.threads,
            }),
            OnnxTask::Generate => TaskConfig::Generate(GenerateConfig {
                model: self.model,
                tokenizer: self.tokenizer,
                input: self.input,
                n_predict: self.n_predict,
                slot_save_path: self.slot_save_path,
                cache_prompt: self.cache_prompt,
                cache_disk: self.cache_disk,
                max_batch: self.max_batch,
                threads: self.threads,
                device: self.device,
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn task(value: serde_json::Value) -> anyhow::Result<TaskConfig> {
        serde_json::from_value::<OnnxConfig>(value)?.into_task()
    }

    #[test]
    fn a_field_of_the_other_task_is_refused() {
        let error =
            task(json!({ "task": "score", "model": "m.onnx", "features": ["1"], "input": "x" }))
                .err()
                .unwrap();
        assert_eq!(error.to_string(), "`input` is not read by task \"score\"");
        assert!(task(json!({ "task": "embeddings", "model": "m.onnx" })).is_err());
        assert!(matches!(
            task(json!({ "task": "embeddings", "model": "m.onnx", "input": "x" })).unwrap(),
            TaskConfig::Embeddings(_)
        ));
    }

    #[test]
    fn only_generate_reads_its_fields() {
        let fields = json!({
            "n_predict": -1, "cache_prompt": false, "slot_save_path": "kv", "cache_disk": 9
        });
        let with = |task_name: &str, fields: serde_json::Value| {
            let mut config = json!({ "task": task_name, "model": "m.onnx" });
            config
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            task(config)
                .map(|t| matches!(t, TaskConfig::Generate(_)))
                .map_err(|e| e.to_string())
        };
        assert_eq!(with("generate", fields.clone()), Ok(true));
        assert_eq!(with("generate", json!({ "input": "x" })), Ok(true));
        for task_name in ["embeddings", "score", "tensor", "transcribe"] {
            for (field, value) in fields.as_object().unwrap() {
                let error = with(task_name, json!({ field: value })).unwrap_err();
                let expected = format!("`{field}` is not read by task \"{task_name}\"");
                assert_eq!(error, expected);
            }
        }
        for (fields, reason) in [
            (json!({ "n_predict": -2 }), "`n_predict`"),
            (
                json!({ "slot_save_path": "kv", "cache_disk": 0 }),
                "positive",
            ),
            (json!({ "cache_disk": 9 }), "`slot_save_path`"),
            (json!({ "max_tokens": 9 }), "unknown field"),
        ] {
            let error = with("generate", fields).unwrap_err();
            assert!(error.contains(reason), "{error}");
        }
    }

    #[test]
    fn a_tensor_answers_with_outputs_or_one_vector() {
        let tensor = |extra: serde_json::Value| {
            let mut config = json!({ "task": "tensor", "model": "m.onnx" });
            config
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            task(config).map(|_| ()).map_err(|e| e.to_string())
        };
        assert!(tensor(json!({})).is_ok());
        assert!(tensor(json!({ "vector": "image_embeds", "pooling": "cls" })).is_ok());
        assert!(
            tensor(json!({ "vector": "a", "outputs": ["b"] }))
                .unwrap_err()
                .contains("not both")
        );
        assert!(
            tensor(json!({ "normalize": false }))
                .unwrap_err()
                .contains("`vector`")
        );
        assert!(
            tensor(json!({ "features": ["1"] }))
                .unwrap_err()
                .contains("not read by task \"tensor\"")
        );
    }

    #[test]
    fn transcribe_reads_only_the_model_folder_and_threads() {
        let config = json!({ "task": "transcribe", "model": "/models/parakeet", "threads": 4 });
        assert!(matches!(task(config).unwrap(), TaskConfig::Transcribe(_)));
        let error = task(json!({ "task": "transcribe", "model": "m", "max_batch": 2 }))
            .err()
            .unwrap();
        assert_eq!(
            error.to_string(),
            "`max_batch` is not read by task \"transcribe\""
        );
        assert!(task(json!({ "task": "transcribe", "model": "m", "device": "auto" })).is_err());
    }

    #[test]
    fn tensor_inputs_are_named_once_and_constants_stand_alone() {
        let tensor = |extra: serde_json::Value| {
            let mut config = json!({ "task": "tensor", "model": "m.onnx" });
            config
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            task(config).map(|_| ()).map_err(|e| e.to_string())
        };
        let inputs = json!({ "input": {}, "state": { "batch": false }, "sr": { "value": 16000 } });
        assert!(tensor(json!({ "inputs": inputs })).is_ok());
        assert!(
            tensor(json!({ "inputs": inputs, "input_name": "input" }))
                .unwrap_err()
                .contains("not both")
        );
        assert!(
            tensor(json!({ "inputs": { "sr": { "value": 1, "from": "x" } } }))
                .unwrap_err()
                .contains("constant")
        );
        assert!(
            task(
                json!({ "task": "score", "model": "m.onnx", "features": ["1"], "inputs": inputs })
            )
            .is_err()
        );
    }
}
