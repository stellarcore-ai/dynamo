// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use dynamo_llm::migration::Migration;
use dynamo_runtime::pipeline::Operator;
use serde_json::json;

// Two four-byte characters followed by a matched stop token ("!").
const TOKENS: [u32; 9] = [1, 2, 3, 4, 1, 5, 4, 4, 8];

struct SplitWorker(usize);

#[async_trait::async_trait]
impl AsyncEngine<Input, Output, Error> for SplitWorker {
    async fn generate(&self, req: Input) -> Result<Output, Error> {
        let start = req.token_ids.len() - 1;
        assert_eq!(req.token_ids[1..], TOKENS[..start]);
        let mut frames = vec![];
        let response = if start == 0 {
            // The old engine cannot emit the trailing partial character.
            json!({"output_ids": TOKENS[..self.0], "text": if self.0 > 4 { "😀" } else { "" },
                   "meta_info": {"finish_reason": null}})
        } else {
            assert_eq!(start, self.0);
            // This engine only sees the remaining bytes as output. Its text
            // cannot reconstruct the character started on the previous worker.
            json!({"output_ids": TOKENS[start..], "text": if start < 4 { "𠀀" } else { "" },
                   "meta_info": {"finish_reason": {"type": "stop", "matched": 8}}})
        };
        frames.push(Annotated::from_data(
            dynamo_sglang_generate::inspect(response, false)?.output,
        ));
        if start == 0 {
            frames.push(Annotated::from_err(
                DynamoError::builder()
                    .error_type(dynamo_runtime::error::ErrorType::Backend(
                        dynamo_runtime::error::BackendError::EngineShutdown,
                    ))
                    .build(),
            ));
        }
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter(frames)),
            req.context(),
        ))
    }
}

struct Route(Arc<Migration>, usize);

#[async_trait::async_trait]
impl AsyncEngine<Input, Output, Error> for Route {
    async fn generate(&self, req: Input) -> Result<Output, Error> {
        self.0.generate(req, Arc::new(SplitWorker(self.1))).await
    }
}

#[tokio::test]
async fn native_text_replay_preserves_each_incomplete_unicode_prefix() {
    let tokenizer = dynamo_llm::tokenizers::Tokenizer::from_file(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/byte-fallback.json"
    ))
    .unwrap();
    for split in [1, 2, 3, 5, 6, 7] {
        let state = state();
        let route = Arc::new(Route(
            Migration::new(1, None, "test-model".into(), state.metrics_clone()),
            split,
        ));
        let payload = json!({"model":"test-model","input_ids":[0],"stream":true,
            "sampling_params":{"max_new_tokens":9,"stop_token_ids":[8]}});
        let response = respond_with_tokenizer(
            state,
            sglang(),
            route,
            payload,
            HeaderMap::new(),
            Some(tokenizer.clone()),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let frames = std::str::from_utf8(&bytes)
            .unwrap()
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|line| *line != "[DONE]")
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();
        let mut ids = vec![];
        let mut text = String::new();
        for frame in frames {
            text.push_str(frame["text"].as_str().expect("native text frame"));
            ids.extend(serde_json::from_value::<Vec<u32>>(frame["output_ids"].clone()).unwrap());
        }
        assert_eq!(ids, TOKENS);
        assert_eq!(text, "😀𠀀", "split after token {split}");
    }
}

#[tokio::test]
async fn context_rejection_precedes_headers_and_accepts_exact_input_limit() {
    struct InputLimit;
    #[async_trait::async_trait]
    impl AsyncEngine<Input, Output, Error> for InputLimit {
        async fn generate(&self, req: Input) -> Result<Output, Error> {
            let item = if req.token_ids.len() > 3 {
                Annotated::from_err(
                    DynamoError::builder()
                        .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
                        .message("prefill input exceeds the deployment limit")
                        .build(),
                )
            } else {
                Annotated::from_data(
                    dynamo_sglang_generate::inspect(
                        json!({
                            "output_ids":[4], "meta_info":{"finish_reason":{"type":"length"}}
                        }),
                        false,
                    )?
                    .output,
                )
            };
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter([item])),
                req.context(),
            ))
        }
    }
    for streaming in [true, false] {
        for len in [3, 4] {
            let response = respond(state(), sglang(), Arc::new(InputLimit),
                json!({"input_ids":vec![1;len], "sampling_params":{"max_new_tokens":4}, "stream":streaming}),
                HeaderMap::new()).await;
            if len == 3 {
                assert_eq!(response.status(), StatusCode::OK);
            } else {
                assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                assert_eq!(
                    json(response).await["error"]["message"],
                    "prefill input exceeds the deployment limit"
                );
            }
        }
    }
}

#[tokio::test]
async fn missing_tokenizer_does_not_replay_a_partial_text_character() {
    let state = state();
    let route = Arc::new(Route(
        Migration::new(1, None, "test-model".into(), state.metrics_clone()),
        1,
    ));
    let response = respond(
        state,
        sglang(),
        route,
        json!({"input_ids":[0],
        "sampling_params":{"max_new_tokens":9}}),
        HeaderMap::new(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn validation_after_native_output_stays_in_the_event_stream() {
    let chunk =
        dynamo_sglang_generate::inspect(json!({"output_ids":[1],"meta_info":{}}), false).unwrap();
    let invalid = DynamoError::builder()
        .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
        .message("late validation")
        .build();
    let engine = ReplayEngine(
        vec![
            Annotated::from_data(chunk.output),
            Annotated::from_err(invalid),
        ],
        false,
    );
    let response = respond(
        state(),
        sglang(),
        Arc::new(engine),
        json!({"input_ids":[1],"stream":true}),
        HeaderMap::new(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let frames = std::str::from_utf8(&bytes).unwrap();
    assert!(frames.find("output_ids").unwrap() < frames.find("late validation").unwrap());
}
