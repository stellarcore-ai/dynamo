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

#[tokio::test(start_paused = true)]
async fn native_headers_and_keepalive_are_bounded_during_dispatch_or_prefill() {
    use dynamo_llm::http::service::service_v2::BackendErrorCheck;
    use std::time::Duration;

    struct SlowWorker {
        dispatch: Duration,
    }
    #[async_trait::async_trait]
    impl AsyncEngine<Input, Output, Error> for SlowWorker {
        async fn generate(&self, req: Input) -> Result<Output, Error> {
            tokio::time::sleep(self.dispatch).await;
            let remaining = Duration::from_secs(40) - self.dispatch;
            let stream = futures::stream::once(async move {
                tokio::time::sleep(remaining).await;
                Annotated::from_data(
                    dynamo_sglang_generate::inspect(
                        json!({
                            "output_ids":[9], "meta_info":{"finish_reason":{"type":"length"}}
                        }),
                        false,
                    )
                    .unwrap()
                    .output,
                )
            });
            Ok(ResponseStream::new(Box::pin(stream), req.context()))
        }
    }
    for check in [
        BackendErrorCheck::Bounded(Duration::from_secs(2)),
        BackendErrorCheck::Skip,
    ] {
        for dispatch in [
            Duration::from_secs(40),
            Duration::ZERO,
            Duration::from_secs(1),
        ] {
            let state = service_v2::HttpService::builder()
                .streaming_backend_error_check(check)
                .sse_keep_alive(Duration::from_secs(15))
                .build()
                .unwrap()
                .state_clone();
            let start = tokio::time::Instant::now();
            let response = respond(
                state,
                sglang(),
                Arc::new(SlowWorker { dispatch }),
                json!({"input_ids":[1],"stream":true}),
                HeaderMap::new(),
            )
            .await;
            let headers = start.elapsed();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                headers,
                if matches!(check, BackendErrorCheck::Skip) {
                    Duration::ZERO
                } else {
                    Duration::from_secs(2)
                }
            );
            let mut body = response.into_body().into_data_stream();
            let heartbeat = body.next().await.unwrap().unwrap();
            assert!(heartbeat.starts_with(b":"));
            assert_eq!(start.elapsed(), headers + Duration::from_secs(15));
            let mut output = Vec::new();
            while let Some(bytes) = body.next().await {
                output.extend(bytes.unwrap());
            }
            assert!(
                std::str::from_utf8(&output)
                    .unwrap()
                    .contains("\"output_ids\":[9]")
            );
        }
    }
}

#[tokio::test]
async fn native_prefill_disconnect_before_output_retries_on_a_replacement() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct Workers(AtomicUsize);
    #[async_trait::async_trait]
    impl AsyncEngine<Input, Output, Error> for Workers {
        async fn generate(&self, req: Input) -> Result<Output, Error> {
            assert_eq!(req.token_ids.as_slice(), &[1, 2]);
            let event = match self.0.fetch_add(1, Ordering::Relaxed) {
                0 => Annotated::from_err(
                    DynamoError::builder()
                        .error_type(dynamo_runtime::error::ErrorType::Backend(
                            dynamo_runtime::error::BackendError::Disconnected,
                        ))
                        .message("prefill peer closed before headers")
                        .build(),
                ),
                1 => Annotated::from_data(
                    dynamo_sglang_generate::inspect(
                        json!({
                            "output_ids":[9], "meta_info":{"finish_reason":{"type":"length"}}
                        }),
                        false,
                    )?
                    .output,
                ),
                _ => panic!("unexpected third attempt"),
            };
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter([event])),
                req.context(),
            ))
        }
    }
    struct Routed(Arc<Migration>, Arc<Workers>);
    #[async_trait::async_trait]
    impl AsyncEngine<Input, Output, Error> for Routed {
        async fn generate(&self, req: Input) -> Result<Output, Error> {
            self.0.generate(req, self.1.clone()).await
        }
    }
    let state = state();
    let workers = Arc::new(Workers::default());
    let route = Arc::new(Routed(
        Migration::new(1, None, "test-model".into(), state.metrics_clone()),
        workers.clone(),
    ));
    let response = respond(
        state,
        sglang(),
        route,
        json!({"input_ids":[1,2],"sampling_params":{"max_new_tokens":1}}),
        HeaderMap::new(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(json(response).await["output_ids"], json!([9]));
    assert_eq!(workers.0.load(Ordering::Relaxed), 2);
}

#[tokio::test(start_paused = true)]
async fn late_dispatch_failure_emits_a_native_error_after_headers() {
    struct DelayedFailure;
    #[async_trait::async_trait]
    impl AsyncEngine<Input, Output, Error> for DelayedFailure {
        async fn generate(&self, _: Input) -> Result<Output, Error> {
            tokio::time::sleep(std::time::Duration::from_secs(4)).await;
            Err(DynamoError::builder()
                .error_type(dynamo_runtime::error::ErrorType::Backend(
                    dynamo_runtime::error::BackendError::EngineShutdown,
                ))
                .message("private shutdown details")
                .build()
                .into())
        }
    }
    let response = respond(
        state(),
        sglang(),
        Arc::new(DelayedFailure),
        json!({"input_ids":[1],"stream":true}),
        HeaderMap::new(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .unwrap();
    let frames = std::str::from_utf8(&bytes).unwrap();
    assert!(frames.contains("\"code\":503"), "{frames}");
    assert!(!frames.contains("private shutdown details"));
}

#[tokio::test(start_paused = true)]
async fn native_stream_with_unset_or_zero_peek_sends_headers_before_worker_validation() {
    use std::time::Duration;

    struct DelayedValidation;
    #[async_trait::async_trait]
    impl AsyncEngine<Input, Output, Error> for DelayedValidation {
        async fn generate(&self, req: Input) -> Result<Output, Error> {
            let output = futures::stream::once(async {
                tokio::time::sleep(Duration::from_secs(1)).await;
                Annotated::from_err(
                    DynamoError::builder()
                        .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
                        .message("input exceeds the deployment limit")
                        .build(),
                )
            });
            Ok(ResponseStream::new(Box::pin(output), req.context()))
        }
    }

    for setting in [None, Some("0")] {
        let state = temp_env::with_var("DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS", setting, || {
            service_v2::HttpService::builder()
                .build()
                .unwrap()
                .state_clone()
        });
        let start = tokio::time::Instant::now();
        let response = respond(
            state,
            sglang(),
            Arc::new(DelayedValidation),
            json!({"input_ids":[1],"stream":true}),
            HeaderMap::new(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(start.elapsed(), Duration::ZERO);
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let frames = std::str::from_utf8(&bytes).unwrap();
        assert!(
            frames.contains("input exceeds the deployment limit"),
            "{frames}"
        );
        assert_eq!(start.elapsed(), Duration::from_secs(1));
    }
}
