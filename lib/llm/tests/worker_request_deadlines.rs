// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{sync::Arc, time::Duration};

use dynamo_llm::{
    http::service::service_v2::HttpService,
    kv_router::plugins::push_router_options,
    model_card::ModelDeploymentCard,
    protocols::{Annotated, openai::chat_completions::NvCreateChatCompletionStreamResponse},
};
use dynamo_runtime::{
    CancellationToken, DistributedRuntime, Runtime,
    distributed::DistributedConfig,
    error::{DynamoError, ErrorClass},
    pipeline::{
        ManyOut, SingleIn,
        network::{
            Ingress,
            egress::push_router::{PushRouter, RouterMode},
        },
    },
};
use serde_json::json;

#[path = "common/ports.rs"]
mod ports;
#[allow(dead_code)]
#[path = "common/scripted_chat_engine.rs"]
mod scripted_chat_engine;

#[tokio::test]
async fn default_deadline_threshold_and_successful_recovery_over_http() {
    // Isolated integration-test binary: keep the reconciliation tick out of the assertion.
    temp_env::async_with_vars(
        [
            ("DYN_RUNTIME_WORKER_DEADLINE_THRESHOLD", None),
            ("DYN_RUNTIME_INHIBITED_DURATION_SECS", Some("3600")),
        ],
        async {
            let deadline = || {
                DynamoError::builder()
                    .class(ErrorClass::DeadlineExceeded)
                    .build()
            };
            let chunk = |text: &str, finish| {
                Annotated::from_data(
            serde_json::from_value::<NvCreateChatCompletionStreamResponse>(json!({
                "id":"chat-test","object":"chat.completion.chunk","created":1,"model":"test",
                "choices":[{"index":0,"delta":{"content":text},"finish_reason":finish}]
            })).unwrap())
            };
            let failed = || Annotated {
                error: Some(deadline()),
                ..Annotated::from_error("deadline")
            };
            let prefill_deadline = || {
                let mut err = deadline();
                err.mark_worker_progress_during_deadline();
                err
            };
            let success = || Ok(vec![chunk("ok", Some("stop"))]);
            let engine = Arc::new(scripted_chat_engine::ScriptedChatEngine::new([
                Err(deadline().into()),
                success(),
                Ok(vec![failed()]),
                success(),
                Err(deadline().into()),
                Ok(vec![chunk("partial", None), failed()]),
                Err(prefill_deadline().into()),
                Ok(vec![Annotated {
                    error: Some(prefill_deadline()),
                    ..Annotated::from_error("deadline")
                }]),
                Err(prefill_deadline().into()),
                Err(deadline().into()),
                Err(deadline().into()),
                Err(deadline().into()), // third deadline without progress
                Err(deadline().into()), // first recovery probe
                success(),              // next recovery probe
                Err(deadline().into()),
                Err(deadline().into()),
                success(),
            ]));
            let runtime = Runtime::from_current().unwrap();
            let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
                .await
                .unwrap();
            let endpoint = drt
                .namespace("deadlines")
                .unwrap()
                .component("backend")
                .unwrap()
                .endpoint("generate");
            let client = endpoint.client().await.unwrap();
            let ingress = Ingress::<SingleIn<_>, ManyOut<_>>::for_engine(engine.clone()).unwrap();
            let worker =
                tokio::spawn(
                    async move { endpoint.endpoint_builder().handler(ingress).start().await },
                );
            tokio::time::timeout(Duration::from_secs(5), client.wait_for_instances())
                .await
                .unwrap()
                .unwrap();
            let worker_id = client.instance_ids_avail()[0];
            let router = PushRouter::from_client_with_options(
                client.clone(),
                RouterMode::RoundRobin,
                push_router_options(),
            )
            .await
            .unwrap();
            let (listener, port) = ports::bind_random_port().await;
            let url = format!(
                "http://{}/v1/chat/completions",
                listener.local_addr().unwrap()
            );
            let http = HttpService::builder()
                .port(port)
                .enable_chat_endpoints(true)
                .build()
                .unwrap();
            let card = ModelDeploymentCard::with_name_only("test");
            http.model_manager()
                .add_chat_completions_model("test", card.mdcsum(), Arc::new(router))
                .unwrap();
            let state = http.state_clone();
            let cancel = CancellationToken::new();
            let service = http.spawn_with_listener(cancel.clone(), listener).await;
            let caller = reqwest::Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(3))
                .build()
                .unwrap();
            let check = async |status: u16| {
                let response = caller
                    .post(&url)
                    .json(&json!({"model":"test","messages":[{"role":"user","content":"hi"}]}))
                    .send()
                    .await
                    .unwrap();
                let code = response.status().as_u16();
                if code == 503 || code == 504 {
                    assert!(!response.headers().contains_key("retry-after"));
                }
                assert_eq!(code, status, "{}", response.text().await.unwrap());
            };
            for status in [
                504, 200, 504, 200, 504, 504, 504, 504, 504, 504, 504, 504, 503,
            ] {
                check(status).await;
            }
            client.override_discovered_instances(vec![worker_id]);
            check(504).await;
            check(503).await;
            client.override_discovered_instances(vec![worker_id]);
            for status in [200, 504, 504, 200] {
                check(status).await;
            }
            use dynamo_llm::http::service::metrics::{Endpoint, ErrorType, RequestType, Status};
            let count = |kind| {
                state.metrics_clone().get_request_counter(
                    "test",
                    &Endpoint::ChatCompletions,
                    &RequestType::Unary,
                    &Status::Error,
                    &kind,
                )
            };
            assert!(count(ErrorType::ResponseTimeout) > 0);
            assert_eq!(count(ErrorType::Internal), 0);
            client.override_discovered_instances(Vec::new());
            check(503).await;
            assert_eq!(engine.take_requests().await.len(), 17);
            cancel.cancel();
            service.await.unwrap().unwrap();
            runtime.shutdown();
            worker.abort();
        },
    )
    .await;
}
