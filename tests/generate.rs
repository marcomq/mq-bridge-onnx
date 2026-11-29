//  mq-bridge-onnx
//  © Copyright 2026, by Marco Mengelkoch
//  Licensed under MIT OR Apache-2.0, see LICENSE file for more details
//  git clone https://github.com/marcomq/mq-bridge-onnx

// Task `generate` on tiny_decoder from make_tiny_decoder.py, which answers the
// sequence's length as the next token, so a cache or mask fed wrong shows.
#![cfg(feature = "generate")]

use std::sync::atomic::{AtomicUsize, Ordering};

use mq_bridge::CanonicalMessage;
use mq_bridge::traits::{CustomEndpointFactory, MessagePublisher};
use mq_bridge_onnx::OnnxFactory;
use serde_json::{Value, json};

const DECODER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/tiny_decoder/model.onnx"
);

async fn generated(extra: Value, prompts: &[&str]) -> Vec<Result<Value, String>> {
    let mut task = json!({ "input": "${payload:text}" });
    task.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    let messages: Vec<Value> = prompts.iter().map(|p| json!({ "text": p })).collect();
    completed(task, &messages).await
}

/// Answers of a new publisher to `messages`, which are requests unless `extra` has `input`.
async fn completed(extra: Value, messages: &[Value]) -> Vec<Result<Value, String>> {
    let mut task = json!({ "task": "generate", "model": DECODER });
    task.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    let publisher: Box<dyn MessagePublisher> =
        OnnxFactory.create_publisher("onnx", &task).await.unwrap();
    let messages: Vec<CanonicalMessage> = messages
        .iter()
        .map(|m| CanonicalMessage::from(m.to_string()))
        .collect();
    publisher
        .lookup_each(&messages)
        .await
        .unwrap()
        .into_iter()
        .map(|a| a.map(Option::unwrap).map_err(|e| e.to_string()))
        .collect()
}

#[tokio::test]
async fn a_prompt_is_continued_until_the_stop_token() {
    let answers = generated(json!({}), &["t1 t2 t3", "t5 t6"]).await;
    assert_eq!(
        answers[0].as_ref().unwrap(),
        &json!({
            "content": "t3 t4 t5 t6 t7", "stop": true, "stop_type": "eos",
            "tokens_evaluated": 3, "tokens_cached": 0,
            "timings": { "cache_n": 0, "prompt_n": 3, "predicted_n": 5 }
        })
    );
    assert_eq!(answers[1].as_ref().unwrap()["content"], "t2 t3 t4 t5 t6 t7");
}

#[tokio::test]
async fn prompts_of_any_length_are_batched_and_answered_in_order() {
    let prompts = ["t1 t2 t3 t4 t5 t6", "t1", "t1 t2 t3", "", "t1 t2"];
    let expected = [
        Some("t6 t7"),
        Some("t1 t2 t3 t4 t5 t6 t7"),
        Some("t3 t4 t5 t6 t7"),
        None,
        Some("t2 t3 t4 t5 t6 t7"),
    ];
    for max_batch in [1, 2, 8] {
        let answers = generated(json!({ "max_batch": max_batch }), &prompts).await;
        for (answer, expected) in answers.iter().zip(expected) {
            match expected {
                Some(text) => assert_eq!(answer.as_ref().unwrap()["content"], text, "{max_batch}"),
                None => assert!(answer.is_err(), "{max_batch}"),
            }
        }
    }
}

#[tokio::test]
async fn a_model_that_padding_would_mislead_gets_none() {
    let prompts = ["t1 t2 t3 t4 t5 t6", "t1", "t1 t2 t3", "t2", "t1 t2"];
    let expected = [
        "t6 t7",
        "t1 t2 t3 t4 t5 t6 t7",
        "t3 t4 t5 t6 t7",
        "t1 t2 t3 t4 t5 t6 t7",
        "t2 t3 t4 t5 t6 t7",
    ];
    for file in [
        "no_mask.onnx",
        "no_positions.onnx",
        "ignores_mask_later.onnx",
    ] {
        let model = DECODER.replace("model.onnx", file);
        let answers = generated(json!({ "model": model }), &prompts).await;
        for (answer, expected) in answers.iter().zip(expected) {
            assert_eq!(answer.as_ref().unwrap()["content"], expected, "{file}");
        }
    }
}

#[tokio::test]
async fn the_operators_of_an_int4_export_run() {
    let prompts = ["t1 t5 t3", "t1 t5 t3 t2 t6", "t4 t6 t5 t7", "t2 t2 t6"];
    let expected = [
        "t2 t6 t4 t3 t7 t5 t4",
        "t4 t3 t7 t5 t4",
        "t7 t6",
        "t3 t3 t7 t4 t4",
    ];
    let tokenizer = DECODER.replace("model.onnx", "tokenizer.json");
    for file in ["int4.onnx", "imported/model.onnx"] {
        let model = DECODER.replace("model.onnx", file);
        for max_batch in [1, 8] {
            let options = json!({ "model": model, "tokenizer": tokenizer, "max_batch": max_batch });
            let answers = generated(options, &prompts).await;
            for (answer, expected) in answers.iter().zip(expected) {
                assert_eq!(
                    answer.as_ref().unwrap()["content"],
                    expected,
                    "{file} {max_batch}"
                );
            }
        }
    }
}

#[tokio::test]
async fn n_predict_cuts_the_generation() {
    let answers = generated(json!({ "n_predict": 2 }), &["t1 t2 t3"]).await;
    let answer = answers[0].as_ref().unwrap();
    assert_eq!(answer["content"], "t3 t4");
    assert_eq!(answer["stop_type"], "limit");
}

#[tokio::test]
async fn an_empty_prompt_fails_alone() {
    let answers = generated(json!({}), &["", "t6"]).await;
    assert!(answers[0].as_ref().unwrap_err().contains("no tokens"));
    assert_eq!(
        answers[1].as_ref().unwrap()["content"],
        "t1 t2 t3 t4 t5 t6 t7"
    );
}

#[tokio::test]
async fn the_context_length_of_config_json_ends_the_generation() {
    let folder = std::env::temp_dir().join(format!("tiny_decoder_{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let fixtures = std::path::Path::new(DECODER).parent().unwrap();
    for file in ["model.onnx", "tokenizer.json", "generation_config.json"] {
        std::fs::copy(fixtures.join(file), folder.join(file)).unwrap();
    }
    std::fs::write(
        folder.join("config.json"),
        r#"{"max_position_embeddings": 5}"#,
    )
    .unwrap();
    let model = folder.join("model.onnx").to_string_lossy().into_owned();
    let answers = generated(
        json!({ "model": model }),
        &["t1 t2 t3", "t1 t1 t1 t1 t1 t1"],
    )
    .await;
    std::fs::remove_dir_all(&folder).unwrap();
    let answer = answers[0].as_ref().unwrap();
    assert_eq!(
        answer["content"], "t3 t4 t5",
        "5 positions in all: {answer}"
    );
    assert_eq!(answer["stop_type"], "limit");
    assert!(answers[1].as_ref().unwrap_err().contains("5 at most"));
}

#[tokio::test]
async fn genai_config_json_stands_in_for_what_the_model_does_not_say() {
    let folder = std::env::temp_dir().join(format!("tiny_genai_{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let fixtures = std::path::Path::new(DECODER).parent().unwrap();
    for file in ["open_dim.onnx", "tokenizer.json"] {
        std::fs::copy(fixtures.join(file), folder.join(file)).unwrap();
    }
    let hints = |context: usize| {
        json!({ "model": {
            "context_length": context, "eos_token_id": 6, "decoder": { "head_size": 2 }
        }})
        .to_string()
    };
    let model = folder.join("open_dim.onnx").to_string_lossy().into_owned();
    let mut answers = Vec::new();
    for context in [100, 4] {
        std::fs::write(folder.join("genai_config.json"), hints(context)).unwrap();
        answers.extend(generated(json!({ "model": model }), &["t1 t2 t3"]).await);
    }
    std::fs::remove_dir_all(&folder).unwrap();
    let stopped = answers[0].as_ref().unwrap();
    assert_eq!(
        stopped["content"], "t3 t4 t5",
        "stops at token 6: {stopped}"
    );
    assert_eq!(stopped["stop_type"], "eos");
    let cut = answers[1].as_ref().unwrap();
    assert_eq!(cut["content"], "t3 t4", "4 positions in all: {cut}");
    assert_eq!(cut["stop_type"], "limit");
}

/// Answers of fixture `model` in a folder of its own, next to the file `config`.
async fn generated_with(
    model: &str,
    config: (&str, Value),
    extra: Value,
    prompts: &[&str],
) -> Vec<Result<Value, String>> {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let count = COUNT.fetch_add(1, Ordering::Relaxed);
    let name = format!("tiny_{model}_{}_{count}", std::process::id());
    let folder = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&folder).unwrap();
    let fixtures = std::path::Path::new(DECODER).parent().unwrap();
    for file in [model, "tokenizer.json", "generation_config.json"] {
        std::fs::copy(fixtures.join(file), folder.join(file)).unwrap();
    }
    std::fs::write(folder.join(config.0), config.1.to_string()).unwrap();
    let mut task = json!({ "model": folder.join(model) });
    task.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    let answers = generated(task, prompts).await;
    std::fs::remove_dir_all(&folder).unwrap();
    answers
}

#[tokio::test]
async fn the_padding_check_reaches_the_cache_when_token_1_stops() {
    let config = ("generation_config.json", json!({ "eos_token_id": [1] }));
    let prompts = ["t1 t2", "t1 t2 t3 t4 t5"];
    let extra = json!({ "n_predict": 3 });
    let answers = generated_with("ignores_mask_later.onnx", config, extra, &prompts).await;
    assert_eq!(answers[0].as_ref().unwrap()["content"], "t2 t3 t4");
}

#[tokio::test]
async fn a_prompt_near_the_context_length_fails_no_other() {
    let config = ("config.json", json!({ "max_position_embeddings": 80 }));
    let long = vec!["t1"; 79].join(" ");
    let prompts = ["t1", long.as_str()];
    let answers = generated_with("position_table.onnx", config, json!({}), &prompts).await;
    assert_eq!(
        answers[0].as_ref().unwrap()["content"],
        "t1 t2 t3 t4 t5 t6 t7"
    );
    assert!(answers[1].is_ok(), "{:?}", answers[1]);
}

#[tokio::test]
async fn a_genai_config_json_that_is_no_object_is_ignored() {
    let config = ("genai_config.json", json!([]));
    let answers = generated_with("model.onnx", config, json!({}), &["t6"]).await;
    assert_eq!(
        answers[0].as_ref().unwrap()["content"],
        "t1 t2 t3 t4 t5 t6 t7"
    );
}

#[tokio::test]
async fn nan_logits_fail_only_their_own_message() {
    let model = DECODER.replace("model.onnx", "nan_at_5.onnx");
    let prompts = ["t1 t2 t3", "t1 t2 t3 t4 t5 t6"];
    let answers = generated(json!({ "model": model }), &prompts).await;
    assert!(answers[0].as_ref().unwrap_err().contains("NaN"));
    assert_eq!(answers[1].as_ref().unwrap()["content"], "t6 t7");
}

#[tokio::test]
async fn a_gap_in_the_tokenizer_ids_hides_no_token() {
    let folder = std::env::temp_dir().join(format!("tiny_gap_{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let fixtures = std::path::Path::new(DECODER).parent().unwrap();
    let text = std::fs::read_to_string(fixtures.join("tokenizer.json")).unwrap();
    let mut tokenizer: Value = serde_json::from_str(&text).unwrap();
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    vocab.remove("t2").unwrap();
    let path = folder.join("tokenizer.json");
    std::fs::write(&path, tokenizer.to_string()).unwrap();
    let answers = generated(json!({ "tokenizer": path }), &["t1 t3 t4"]).await;
    std::fs::remove_dir_all(&folder).unwrap();
    assert_eq!(answers[0].as_ref().unwrap()["content"], "t3 t4 t5 t6 t7");
}

#[tokio::test]
async fn requests_have_their_own_limits_and_fail_alone() {
    let requests = [
        json!({ "prompt": "t1 t2 t3" }),
        json!({ "prompt": "t1 t2 t3", "n_predict": 2 }),
        json!({ "prompt": "t1 t2 t3", "n_predict": 0 }),
        json!({ "prompt": "t1 t2 t3", "n_predict": -1 }),
        json!({ "prompt": "t1 t2 t3", "temperature": 0.8 }),
        json!({ "prompt": ["t1"] }),
        json!({ "text": "t1" }),
        json!({ "prompt": "t6", "n_predict": 1, "cache_prompt": false }),
    ];
    let expected = [
        Ok(("t3 t4 t5", "limit")),
        Ok(("t3 t4", "limit")),
        Ok(("", "limit")),
        Err("context length"),
        Err("`temperature`"),
        Err("`prompt`"),
        Err("`text`"),
        Ok(("t1", "limit")),
    ];
    let answers = completed(json!({ "n_predict": 3 }), &requests).await;
    for (answer, expected) in answers.iter().zip(expected) {
        match expected {
            Ok((content, stop_type)) => {
                let answer = answer.as_ref().unwrap();
                assert_eq!(answer["content"], content);
                assert_eq!(answer["stop_type"], stop_type);
            }
            Err(reason) => assert!(answer.as_ref().unwrap_err().contains(reason), "{answer:?}"),
        }
    }
}

#[tokio::test]
async fn n_predict_minus_1_needs_and_reaches_the_context_length() {
    let task = json!({ "task": "generate", "model": DECODER, "n_predict": -1 });
    let error = OnnxFactory.create_publisher("onnx", &task).await.err();
    assert!(format!("{:#}", error.unwrap()).contains("context length"));
    let config = ("config.json", json!({ "max_position_embeddings": 5 }));
    let extra = json!({ "n_predict": -1 });
    let prompts = ["t1 t2 t3", "t1 t2 t3 t4 t5"];
    let answers = generated_with("model.onnx", config, extra, &prompts).await;
    let answer = answers[0].as_ref().unwrap();
    assert_eq!(answer["content"], "t3 t4 t5");
    assert_eq!(answer["stop_type"], "limit");
    assert_eq!(answers[1].as_ref().unwrap()["content"], "t5");
}

#[tokio::test]
async fn a_context_length_of_0_is_refused() {
    let folder = std::env::temp_dir().join(format!("tiny_zero_{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let fixtures = std::path::Path::new(DECODER).parent().unwrap();
    for file in ["model.onnx", "tokenizer.json"] {
        std::fs::copy(fixtures.join(file), folder.join(file)).unwrap();
    }
    let task = json!({ "task": "generate", "model": folder.join("model.onnx") });
    let genai = |context: usize| json!({ "model": { "context_length": context } });
    let mut errors = Vec::new();
    for (config, genai) in [
        (json!({ "max_position_embeddings": 0 }), genai(5)),
        (json!({}), genai(0)),
        (json!({ "max_position_embeddings": -1 }), genai(5)),
    ] {
        std::fs::write(folder.join("config.json"), config.to_string()).unwrap();
        std::fs::write(folder.join("genai_config.json"), genai.to_string()).unwrap();
        let opened = OnnxFactory.create_publisher("onnx", &task).await;
        errors.push(opened.err().map(|e| format!("{e:#}")));
    }
    std::fs::remove_dir_all(&folder).unwrap();
    for (error, place) in errors.iter().zip([
        "`max_position_embeddings` in config.json",
        "`model.context_length` in genai_config.json",
    ]) {
        assert!(error.as_ref().unwrap().contains(place), "{error:?}");
    }
    assert_eq!(errors[2], None, "an invalid value is no limit");
}

/// Files in a folder of stored blocks.
fn stored(folder: &std::path::Path) -> usize {
    std::fs::read_dir(folder).map_or(0, |files| files.count())
}

#[tokio::test]
async fn a_restarted_publisher_resumes_stored_prompts() {
    let folder = std::env::temp_dir().join(format!("tiny_resume_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    let long: String = (0..70).map(|i| format!("t{} ", 1 + i * i % 7)).collect();
    let options = |store: &str| {
        json!({
            "model": DECODER.replace("model.onnx", "int4.onnx"),
            "slot_save_path": folder.join(store), "n_predict": 5
        })
    };
    let request = [json!({ "prompt": long })];
    let plain = completed(
        json!({ "model": options("")["model"], "n_predict": 5 }),
        &request,
    )
    .await;
    let plain = plain[0].as_ref().unwrap();

    // Computed, then found by others, whether it was answered or only read.
    let warm_ups = [
        json!({ "prompt": long }),
        json!({ "prompt": long, "n_predict": 0 }),
    ];
    for (store, warm_up) in ["answered", "read"].into_iter().zip(warm_ups) {
        let cold = completed(options(store), &[warm_up]).await;
        assert_eq!(cold[0].as_ref().unwrap()["tokens_cached"], 0);
        assert_eq!(stored(&folder.join(store)), 1, "{store}");
        let warm = completed(options(store), &request).await;
        let warm = warm[0].as_ref().unwrap();
        assert_eq!(warm["content"], plain["content"]);
        assert_eq!(warm["tokens_evaluated"], 70);
        assert_eq!(warm["tokens_cached"], 64);
        assert_eq!(
            warm["timings"],
            json!({ "cache_n": 64, "prompt_n": 6, "predicted_n": plain["timings"]["predicted_n"] })
        );
    }

    // Others in the batch neither make a prompt use the cache nor keep it from it.
    let other = long.replace("t1", "t2");
    let requests = [
        json!({ "prompt": long }),
        json!({ "prompt": long, "cache_prompt": false }),
        json!({ "prompt": other, "cache_prompt": false }),
    ];
    let answers = completed(options("read"), &requests).await;
    let cached = answers
        .iter()
        .map(|a| &a.as_ref().unwrap()["tokens_cached"]);
    assert_eq!(cached.collect::<Vec<_>>(), [64, 0, 0]);
    assert_eq!(answers[1].as_ref().unwrap()["content"], plain["content"]);
    assert_eq!(stored(&folder.join("read")), 1);
    std::fs::remove_dir_all(&folder).unwrap();
}

#[tokio::test]
async fn a_model_that_copies_its_cache_answers_without_stored_blocks() {
    let folder = std::env::temp_dir().join(format!("tiny_copied_{}", std::process::id()));
    let answers = completed(
        json!({ "slot_save_path": folder }),
        &[json!({ "prompt": "t1 t2 t3" })],
    )
    .await;
    assert_eq!(answers[0].as_ref().unwrap()["content"], "t3 t4 t5 t6 t7");
    assert!(!folder.exists());
}

#[tokio::test]
async fn a_model_without_a_cache_is_refused() {
    let task = json!({
        "task": "generate",
        "model": concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_tensor.onnx"),
        "input": "${payload:text}",
        "tokenizer": concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_decoder/tokenizer.json"),
    });
    let error = OnnxFactory
        .create_publisher("onnx", &task)
        .await
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("'logits'"), "{error:#}");
}
