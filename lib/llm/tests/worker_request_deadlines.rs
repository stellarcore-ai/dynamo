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
async fn alternating_success_resets_deadlines_and_a_stalled_only_worker_returns_503() {
    // Isolated integration-test binary: keep the reconciliation tick out of the assertion.
    temp_env::async_with_vars(
        [
            ("DYN_RUNTIME_WORKER_DEADLINE_THRESHOLD", Some("2")),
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
            let success = || Ok(vec![chunk("ok", Some("stop"))]);
            let engine = Arc::new(scripted_chat_engine::ScriptedChatEngine::new([
                Err(deadline().into()),
                success(),
                Ok(vec![failed()]),
                success(),
                Err(deadline().into()),
                Ok(vec![chunk("partial", None), failed()]),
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
            let router = PushRouter::from_client_with_options(
                client,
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
            let cancel = CancellationToken::new();
            let service = http.spawn_with_listener(cancel.clone(), listener).await;
            let caller = reqwest::Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(3))
                .build()
                .unwrap();
            for status in [504, 200, 504, 200, 504, 504, 503] {
                let response = caller
                    .post(&url)
                    .json(&json!({"model":"test","messages":[{"role":"user","content":"hi"}]}))
                    .send()
                    .await
                    .unwrap();
                let code = response.status().as_u16();
                assert_eq!(code, status, "{}", response.text().await.unwrap());
            }
            assert_eq!(engine.take_requests().await.len(), 6);
            cancel.cancel();
            service.await.unwrap().unwrap();
            runtime.shutdown();
            worker.abort();
        },
    )
    .await;
}
