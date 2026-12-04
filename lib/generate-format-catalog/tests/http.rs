// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use axum::{
    body::Body,
    http::{HeaderMap, Request, StatusCode},
    response::Response,
};
use dynamo_llm::generate_format::{ClientRequest, SharedFormat};
use dynamo_llm::http::service::{format_generate, service_v2};
use dynamo_llm::protocols::{
    Annotated,
    common::llm_backend::{LLMEngineOutput, PreprocessedRequest},
};
use dynamo_runtime::engine::{AsyncEngine, ResponseStream};
use dynamo_runtime::error::DynamoError;
use dynamo_runtime::pipeline::{AsyncEngineContextProvider, Error, ManyOut, SingleIn};
use futures::StreamExt;
use serde_json::Value;
use std::sync::Arc;
use tower::ServiceExt;
type Input = SingleIn<PreprocessedRequest>;
type Output = ManyOut<Annotated<LLMEngineOutput>>;
const CANCELLED: StatusCode = match StatusCode::from_u16(499) {
    Ok(status) => status,
    Err(_) => unreachable!(),
};

struct FailingEngine(dynamo_runtime::error::ErrorType);

#[async_trait::async_trait]
impl AsyncEngine<Input, Output, Error> for FailingEngine {
    async fn generate(&self, _request: Input) -> Result<Output, Error> {
        let mut error = DynamoError::builder()
            .error_type(self.0)
            .message("private worker details");
        if self.0 == dynamo_runtime::error::ErrorType::DeadlineExceeded {
            error = error.reason(
                dynamo_runtime::error::ErrorReason::new("router.queue_deadline_exceeded").unwrap(),
            );
        }
        Err(error.build().into())
    }
}

use dynamo_llm::http::service::metrics::{Endpoint, ErrorType, RequestType, Status};
use dynamo_runtime::protocols::maybe_error::MaybeError;

fn sglang() -> SharedFormat {
    Arc::new(dynamo_sglang_generate::SglangFormat::native())
}

async fn respond(
    state: Arc<service_v2::State>,
    format: SharedFormat,
    engine: dynamo_llm::types::openai::generate::GenerateStreamingEngine,
    body: Value,
    headers: HeaderMap,
) -> Response {
    respond_with_tokenizer(state, format, engine, body, headers, None).await
}

async fn respond_with_tokenizer(
    state: Arc<service_v2::State>,
    format: SharedFormat,
    engine: dynamo_llm::types::openai::generate::GenerateStreamingEngine,
    body: Value,
    mut headers: HeaderMap,
    tokenizer: Option<dynamo_llm::tokenizers::Tokenizer>,
) -> Response {
    let mut card = dynamo_llm::model_card::ModelDeploymentCard::with_name_only("test-model");
    card.runtime_config
        .runtime_data
        .insert(format.capability().into(), Value::Bool(true));
    let mut ws = dynamo_llm::discovery::WorkerSet::new("test".into(), "test".into(), card)
        .with_generate_engine(engine);
    if let Some(tokenizer) = tokenizer {
        ws = ws.with_generate_tokenizer(tokenizer);
    }
    assert!(state.manager().add_worker_set("test-model", "test", ws));
    let (_, router) = format_generate::router(state, None, format);
    let mut request = Request::post("/generate")
        .body(Body::from(body.to_string()))
        .unwrap();
    headers.insert("content-type", "application/json".parse().unwrap());
    *request.headers_mut() = headers;
    router.oneshot(request).await.unwrap()
}

fn state() -> Arc<service_v2::State> {
    service_v2::HttpService::builder()
        .streaming_backend_error_check(service_v2::BackendErrorCheck::Bounded(
            std::time::Duration::from_secs(2),
        ))
        .build()
        .unwrap()
        .state_clone()
}

async fn json(response: Response) -> Value {
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    serde_json::from_slice(&body).unwrap()
}

#[tokio::test]
async fn generate_retains_explicit_and_implicit_model_after_worker_loss() {
    for (format, valid) in [
        (sglang(), serde_json::json!({"input_ids":[1]})),
        (
            Arc::new(dynamo_vllm_generate::VllmFormat) as SharedFormat,
            serde_json::json!({"model":"test-model","token_ids":[1],"sampling_params":{}}),
        ),
    ] {
        let state = temp_env::with_var("DYN_HTTP_MODEL_UNAVAILABLE_GRACE_SECS", Some("600"), state);
        use dynamo_llm::{
            discovery::WorkerSet, model_card::ModelDeploymentCard, worker_type::WorkerType,
        };
        let manager = state.manager();
        let pd_set = |role, peer| {
            let mut card = ModelDeploymentCard::with_name_only("test-model");
            card.worker_type = Some(role);
            card.needs = vec![vec![peer]];
            card.runtime_config
                .runtime_data
                .insert(format.capability().into(), true.into());
            WorkerSet::new("deployment".into(), card.mdcsum().into(), card)
        };
        let output = LLMEngineOutput {
            token_ids: vec![1],
            finish_reason: Some(dynamo_llm::protocols::common::FinishReason::Length),
            engine_data: Some(
                serde_json::json!({"sglang_response":{"output_ids":[1],"text":"ok"}}),
            ),
            ..Default::default()
        };
        let add_decode = || {
            assert!(manager.add_worker_set(
                "test-model",
                "decode",
                pd_set(WorkerType::Decode, WorkerType::Prefill).with_generate_engine(Arc::new(
                    ReplayEngine(vec![Annotated::from_data(output.clone())], false)
                ))
            ))
        };
        let add_prefill = |key| {
            assert!(manager.add_worker_set(
                "test-model",
                key,
                pd_set(WorkerType::Prefill, WorkerType::Decode)
            ))
        };
        let remove = |key| {
            manager.remove_worker_set("test-model", key).unwrap();
        };
        let (_, router) = format_generate::router(state.clone(), None, format.clone());
        let call = async |body: Value| {
            router
                .clone()
                .oneshot(
                    Request::post("/generate")
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap()
        };
        let check = async |status: StatusCode, departed: bool| {
            let response = call(valid.clone()).await;
            assert_eq!(response.status(), status);
            if status == StatusCode::SERVICE_UNAVAILABLE {
                assert!(!response.headers().contains_key("retry-after"));
                if departed {
                    assert_eq!(
                        json(response).await["error"]["type"],
                        "model_temporarily_unavailable"
                    );
                }
            }
        };
        add_prefill("prefill");
        if valid.get("model").is_some() {
            check(StatusCode::SERVICE_UNAVAILABLE, false).await;
        }
        add_decode();
        check(StatusCode::OK, false).await;
        remove("prefill");
        check(StatusCode::SERVICE_UNAVAILABLE, false).await;
        add_prefill("prefill");
        check(StatusCode::OK, false).await;
        remove("decode");
        check(StatusCode::SERVICE_UNAVAILABLE, true).await;
        tokio::time::pause();
        tokio::time::advance(std::time::Duration::from_secs(181)).await;
        check(StatusCode::SERVICE_UNAVAILABLE, true).await;
        tokio::time::advance(std::time::Duration::from_secs(420)).await;
        check(StatusCode::NOT_FOUND, false).await;
        add_prefill("prefill-b");
        remove("prefill-b");
        check(StatusCode::NOT_FOUND, false).await;
        remove("prefill");
        check(StatusCode::NOT_FOUND, false).await;
        tokio::time::resume();
        add_prefill("prefill");
        add_decode();
        add_prefill("prefill-b");
        remove("decode");
        check(StatusCode::SERVICE_UNAVAILABLE, true).await;
        remove("prefill-b");
        check(StatusCode::SERVICE_UNAVAILABLE, true).await;
        remove("prefill");
        check(StatusCode::SERVICE_UNAVAILABLE, true).await;
        add_prefill("prefill");
        check(StatusCode::SERVICE_UNAVAILABLE, true).await;
        add_decode();
        check(StatusCode::OK, false).await;
    }
}

struct ReplayEngine(Vec<Annotated<LLMEngineOutput>>, bool);

#[async_trait::async_trait]
impl AsyncEngine<Input, Output, Error> for ReplayEngine {
    async fn generate(&self, request: Input) -> Result<Output, Error> {
        let stream = Box::pin(
            futures::stream::iter(self.0.clone())
                .chain(futures::stream::pending().take(usize::from(self.1))),
        );
        Ok(ResponseStream::new(stream, request.context()))
    }
}

#[tokio::test]
async fn native_responses_record_cached_token_metrics() {
    struct MetricsEngine(Arc<prometheus::Registry>, LLMEngineOutput);

    #[async_trait::async_trait]
    impl AsyncEngine<Input, Output, Error> for MetricsEngine {
        async fn generate(&self, request: Input) -> Result<Output, Error> {
            let families = self.0.gather();
            for (name, expected) in [
                ("dynamo_frontend_awaiting_first_token_requests", 1.0),
                ("dynamo_frontend_inflight_input_tokens", 3.0),
            ] {
                let family = families
                    .iter()
                    .find(|family| family.name() == name)
                    .unwrap();
                let value: f64 = family
                    .get_metric()
                    .iter()
                    .map(|metric| metric.get_gauge().value())
                    .sum();
                assert_eq!(value, expected, "{name} before engine output");
            }
            ReplayEngine(vec![Annotated::from_data(self.1.clone())], false)
                .generate(request)
                .await
        }
    }
    for stream in [false, true] {
        let state = state();
        let registry = Arc::new(prometheus::Registry::new());
        state.metrics_clone().register(&registry).unwrap();
        let output = dynamo_sglang_generate::inspect(
            serde_json::json!({"output_ids": [7], "meta_info": {
                "finish_reason": {"type": "length"}, "prompt_tokens": 3,
                "completion_tokens": 1, "cached_tokens": 2,
            }}),
            false,
        )
        .unwrap()
        .output;
        let response = respond(
            state,
            sglang(),
            Arc::new(MetricsEngine(registry.clone(), output)),
            serde_json::json!({"input_ids": [1, 2, 3], "stream": stream}),
            HeaderMap::new(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let families = registry.gather();
        let cached = families
            .iter()
            .find(|family| family.name() == "dynamo_frontend_cached_tokens")
            .unwrap();
        let histogram = cached.get_metric()[0].get_histogram();
        assert_eq!(histogram.get_sample_count(), 1);
        assert_eq!(histogram.get_sample_sum(), 2.0);
        for (name, expected) in [
            ("dynamo_frontend_input_tokens_total", 3.0),
            ("dynamo_frontend_output_tokens_total", 1.0),
        ] {
            let family = families
                .iter()
                .find(|family| family.name() == name)
                .unwrap();
            assert_eq!(
                family.get_metric()[0].get_counter().value(),
                expected,
                "{name}"
            );
        }
        for name in [
            "dynamo_frontend_awaiting_first_token_requests",
            "dynamo_frontend_inflight_input_tokens",
        ] {
            let family = families
                .iter()
                .find(|family| family.name() == name)
                .unwrap();
            assert!(
                family
                    .get_metric()
                    .iter()
                    .all(|metric| metric.get_gauge().value() == 0.0),
                "{name} after completion"
            );
        }
    }
}

#[tokio::test]
async fn vllm_format_preserves_binding_terminal_status_and_wire_shape() {
    use dynamo_llm::protocols::common::FinishReason;
    for (finish, missing_logprobs, status) in [
        (FinishReason::Length, false, StatusCode::OK),
        (FinishReason::Cancelled, false, CANCELLED),
        (
            FinishReason::Length,
            true,
            StatusCode::INTERNAL_SERVER_ERROR,
        ),
        (
            FinishReason::Error("private engine detail".into()),
            false,
            StatusCode::INTERNAL_SERVER_ERROR,
        ),
    ] {
        let format: SharedFormat = Arc::new(dynamo_vllm_generate::VllmFormat);
        let mut headers = HeaderMap::new();
        headers.insert("content-type", "application/json".parse().unwrap());
        headers.insert("x-request-id", "header-id".parse().unwrap());
        headers.insert("x-data-parallel-rank", "3".parse().unwrap());
        let body = serde_json::json!({
            "token_ids": [1], "sampling_params": if missing_logprobs {
                serde_json::json!({"logprobs": 1})
            } else { serde_json::json!({}) },
            "request_id": "body-id", "priority": -7,
        })
        .to_string();
        let opened = format
            .open(ClientRequest {
                body: body.as_bytes(),
                headers: &headers,
                default_request_id: "default-id",
            })
            .unwrap();
        assert_eq!(opened.request_id, "header-id");
        let bound = (opened.bind)(&dynamo_sglang_generate::testkit::worker()).unwrap();
        let hints = bound.request.routing.as_ref().unwrap();
        assert_eq!(hints.dp_rank, Some(3));
        assert_eq!(hints.priority, Some(7));
        let state = service_v2::HttpService::builder()
            .build()
            .unwrap()
            .state_clone();
        let output = LLMEngineOutput {
            token_ids: vec![2, 3],
            finish_reason: (!missing_logprobs).then_some(finish),
            ..Default::default()
        };
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            respond(
                state,
                format,
                Arc::new(ReplayEngine(
                    vec![Annotated::from_data(output)],
                    status != StatusCode::OK,
                )),
                serde_json::from_str(&body).unwrap(),
                headers,
            ),
        )
        .await
        .expect("invalid output must fail before the worker stream ends");
        assert_eq!(response.status(), status);
        let body = json(response).await;
        if status == StatusCode::OK {
            assert_eq!(body["request_id"], "header-id");
            assert_eq!(body["choices"][0]["token_ids"], serde_json::json!([2, 3]));
            assert_eq!(body["choices"][0]["finish_reason"], "length");
        } else {
            assert_eq!(body["error"]["code"], status.as_u16());
            assert!(!body.to_string().contains("private engine detail"));
        }
    }
}

#[tokio::test]
async fn unary_dispatch_joins_chunks_and_maps_stream_errors() {
    let chunk = |ids: Value| {
        Annotated::from_data(LLMEngineOutput {
            engine_data: Some(serde_json::json!({"sglang_response": {"output_ids": ids}})),
            ..Default::default()
        })
    };
    let invalid = DynamoError::builder()
        .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
        .message("bad sampling params")
        .build();
    for (outputs, status, body) in [
        (
            vec![chunk(serde_json::json!([5])), chunk(serde_json::json!([6]))],
            StatusCode::OK,
            serde_json::json!({"output_ids": [5, 6]}),
        ),
        (
            vec![chunk(serde_json::json!([5])), Annotated::from_err(invalid)],
            StatusCode::BAD_REQUEST,
            serde_json::json!({"error": {"message": "bad sampling params"}}),
        ),
        (
            vec![Annotated::from_data(LLMEngineOutput::default())],
            StatusCode::INTERNAL_SERVER_ERROR,
            serde_json::json!({"error": {"message": "Internal server error"}}),
        ),
    ] {
        let state = service_v2::HttpService::builder()
            .build()
            .unwrap()
            .state_clone();
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            respond(
                state,
                sglang(),
                Arc::new(ReplayEngine(outputs, status != StatusCode::OK)),
                serde_json::json!({"input_ids":[1]}),
                HeaderMap::new(),
            ),
        )
        .await
        .expect("stream errors must fail before the worker stream ends");
        assert_eq!(response.status(), status);
        assert_eq!(json(response).await, body);
    }
}

#[tokio::test]
async fn custom_codec_renders_raw_and_decoded_request_errors() {
    use dynamo_sglang_generate::{ClientCodec, SglangFormat};

    struct Codec;
    impl ClientCodec for Codec {
        fn error_body(&self, message: &str) -> Value {
            serde_json::json!({"custom_failure": message})
        }
    }

    let format: SharedFormat = Arc::new(SglangFormat::with_codec("custom-errors", Codec));
    for body in [b"{".as_slice(), br#"{"input_ids":"invalid"}"#] {
        for (format, custom) in [(sglang(), false), (format.clone(), true)] {
            let (_, router) = format_generate::router(state(), None, format);
            let response = router
                .oneshot(
                    Request::post("/generate")
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_vec()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let body = json(response).await;
            if !custom {
                assert_eq!(body["object"], "error");
                assert_eq!(body["code"], 400);
                continue;
            }
            assert!(
                body["custom_failure"]
                    .as_str()
                    .unwrap()
                    .starts_with("Failed to ")
            );
            assert_eq!(body.as_object().unwrap().len(), 1);
        }
    }
}

#[tokio::test]
async fn overlapping_public_ids_have_independent_cancellation_contexts() {
    use dynamo_runtime::pipeline::AsyncEngineContext;
    type Captured = Arc<dyn AsyncEngineContext>;
    struct Capture(tokio::sync::mpsc::UnboundedSender<Captured>);
    #[async_trait::async_trait]
    impl AsyncEngine<Input, Output, Error> for Capture {
        async fn generate(&self, request: Input) -> Result<Output, Error> {
            assert_eq!(
                request.content().extra_args.as_ref().unwrap()["sglang_tito"]["rid"],
                "same-public-id"
            );
            self.0.send(request.context()).unwrap();
            Ok(ResponseStream::new(
                Box::pin(futures::stream::pending()),
                request.context(),
            ))
        }
    }
    let state = state();
    let format = sglang();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let mut card = dynamo_llm::model_card::ModelDeploymentCard::with_name_only("test-model");
    card.runtime_config
        .runtime_data
        .insert(format.capability().into(), Value::Bool(true));
    let ws = dynamo_llm::discovery::WorkerSet::new("test".into(), "test".into(), card)
        .with_generate_engine(Arc::new(Capture(tx)));
    assert!(state.manager().add_worker_set("test-model", "test", ws));
    let (_, router) = format_generate::router(state, None, format);
    let request = || {
        Request::post("/generate")
            .header("content-type", "application/json")
            .header("x-request-id", "same-public-id")
            .body(Body::from(r#"{"rid":"same-public-id","input_ids":[1]}"#))
            .unwrap()
    };
    let a = tokio::spawn(router.clone().oneshot(request()));
    let b = tokio::spawn(router.oneshot(request()));
    let first = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
        .await
        .unwrap()
        .unwrap();
    let second = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_ne!(first.id(), "same-public-id");
    assert_ne!(first.id(), second.id());
    assert!(!Arc::ptr_eq(&first, &second));
    first.stop_generating();
    assert!(!second.is_stopped());
    second.stop_generating();
    a.abort();
    b.abort();
}

#[tokio::test]
async fn format_request_id_is_correlation_only() {
    struct IdentityEngine;
    #[async_trait::async_trait]
    impl AsyncEngine<Input, Output, Error> for IdentityEngine {
        async fn generate(&self, request: Input) -> Result<Output, Error> {
            // The server mints the context id; the client's id only reaches the envelope.
            assert!(uuid::Uuid::parse_str(request.context().id()).is_ok());
            let extra = request.content().extra_args.as_ref().unwrap();
            let envelope_id = extra["sglang_tito"]["rid"]
                .as_str()
                .or_else(|| extra["vllm_tito"]["request_id"].as_str());
            assert_eq!(envelope_id, Some("client-id"));
            let output = LLMEngineOutput {
                token_ids: vec![7],
                finish_reason: Some(dynamo_llm::protocols::common::FinishReason::Length),
                engine_data: Some(serde_json::json!({"sglang_response": {
                    "output_ids": [7], "meta_info": {"id": "engine-private"}
                }})),
                ..Default::default()
            };
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter([Annotated::from_data(output)])),
                request.context(),
            ))
        }
    }
    for (format, body, header_id) in [
        (
            sglang(),
            serde_json::json!({"input_ids": [1], "rid": "client-id"}),
            "header-id",
        ),
        (
            Arc::new(dynamo_vllm_generate::VllmFormat) as SharedFormat,
            serde_json::json!({"token_ids": [1], "sampling_params": {}, "request_id": "body-id"}),
            "client-id",
        ),
    ] {
        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", header_id.parse().unwrap());
        let response = respond(state(), format, Arc::new(IdentityEngine), body, headers).await;
        assert_eq!(response.status(), StatusCode::OK);
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
    }
}

/// Echoes each request's tokens after both are in flight, and records the
/// context id and envelope id the worker saw.
struct ConcurrentEchoEngine {
    barrier: tokio::sync::Barrier,
    seen: std::sync::Mutex<Vec<(String, Option<String>)>>,
}

#[async_trait::async_trait]
impl AsyncEngine<Input, Output, Error> for ConcurrentEchoEngine {
    async fn generate(&self, request: Input) -> Result<Output, Error> {
        let extra = request.content().extra_args.as_ref().unwrap();
        let envelope_id = extra["sglang_tito"]["rid"]
            .as_str()
            .or_else(|| extra["vllm_tito"]["request_id"].as_str())
            .map(str::to_string);
        self.seen
            .lock()
            .unwrap()
            .push((request.context().id().to_string(), envelope_id));
        self.barrier.wait().await;
        let token_ids = request.content().token_ids.to_vec();
        let output = LLMEngineOutput {
            token_ids: token_ids.clone(),
            finish_reason: Some(dynamo_llm::protocols::common::FinishReason::Stop),
            engine_data: Some(serde_json::json!({"sglang_response": {"output_ids": token_ids}})),
            ..Default::default()
        };
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([Annotated::from_data(output)])),
            request.context(),
        ))
    }
}

/// Concurrent requests sharing a client id each get their own output through
/// the frontend pipeline, which matches responses to callers by context id.
#[tokio::test]
async fn concurrent_requests_sharing_a_client_id_get_their_own_output() {
    use dynamo_runtime::pipeline::{ServiceBackend, ServiceFrontend, Source};
    for (format, body, header_id) in [
        (
            sglang(),
            serde_json::json!({"rid": "shared-id", "stream": false}),
            None,
        ),
        (
            Arc::new(dynamo_vllm_generate::VllmFormat) as SharedFormat,
            serde_json::json!({"sampling_params": {}}),
            Some("shared-id"),
        ),
    ] {
        let engine = Arc::new(ConcurrentEchoEngine {
            barrier: tokio::sync::Barrier::new(2),
            seen: std::sync::Mutex::new(Vec::new()),
        });
        let frontend = ServiceFrontend::<Input, Output>::new();
        let pipeline = frontend
            .link(ServiceBackend::from_engine(engine.clone()))
            .unwrap()
            .link_terminal(frontend)
            .unwrap();
        let state = state();
        let mut card = dynamo_llm::model_card::ModelDeploymentCard::with_name_only("test-model");
        card.runtime_config
            .runtime_data
            .insert(format.capability().into(), Value::Bool(true));
        let ws = dynamo_llm::discovery::WorkerSet::new("test".into(), "test".into(), card)
            .with_generate_engine(pipeline);
        assert!(state.manager().add_worker_set("test-model", "test", ws));
        let (_, router) = format_generate::router(state, None, format.clone());
        let tokens_key = if format.name() == "sglang" {
            "input_ids"
        } else {
            "token_ids"
        };
        let send = |tokens: Vec<u32>| {
            let mut body = body.clone();
            body[tokens_key] = serde_json::json!(tokens);
            let mut request = Request::post("/generate").header("content-type", "application/json");
            if let Some(id) = header_id {
                request = request.header("x-request-id", id);
            }
            router
                .clone()
                .oneshot(request.body(Body::from(body.to_string())).unwrap())
        };
        let (first, second) = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            futures::future::join(send(vec![1, 2, 3]), send(vec![7, 8])),
        )
        .await
        .expect("concurrent generate requests must not hang");
        for (response, expected) in [(first, [1, 2, 3].as_slice()), (second, &[7, 8])] {
            let response = response.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let body = json(response).await;
            let token_ids = if format.name() == "sglang" {
                &body["output_ids"]
            } else {
                assert_eq!(body["request_id"], "shared-id");
                &body["choices"][0]["token_ids"]
            };
            assert_eq!(token_ids, &serde_json::json!(expected));
        }
        let seen = engine.seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_ne!(
            seen[0].0, seen[1].0,
            "each request needs its own context id"
        );
        for (context_id, envelope_id) in seen.iter() {
            assert_ne!(context_id, "shared-id");
            assert_eq!(envelope_id.as_deref(), Some("shared-id"));
        }
    }
}

#[path = "http/compatibility.rs"]
mod compatibility;

#[tokio::test]
async fn streaming_preserves_json_bytes_and_event_order() {
    let values = [
        serde_json::json!({"output_ids": [1], "text": "\"雪\"\n\r\\"}),
        serde_json::json!({"output_ids": [2], "custom": [null, true, {"a": 1.25}]}),
    ];
    let outputs = values
        .iter()
        .map(|value| {
            Annotated::from_data(LLMEngineOutput {
                token_ids: vec![1],
                engine_data: Some(serde_json::json!({"sglang_response": value})),
                ..Default::default()
            })
        })
        .collect();
    let response = respond(
        state(),
        sglang(),
        Arc::new(ReplayEngine(outputs, false)),
        serde_json::json!({"input_ids": [1], "stream": true}),
        HeaderMap::new(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let actual = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let mut expected = values
        .iter()
        .map(|value| format!("data: {value}\n\n"))
        .collect::<String>();
    expected.push_str("data: [DONE]\n\n");
    assert_eq!(actual.as_ref(), expected.as_bytes());
}

#[path = "http/error_policy.rs"]
mod error_policy;

#[tokio::test]
async fn stopped_worker_with_no_replacement_is_unavailable() {
    let shutdown = dynamo_runtime::error::ErrorType::Backend(
        dynamo_runtime::error::BackendError::EngineShutdown,
    );
    for streaming in [false, true] {
        let failure = DynamoError::builder()
            .error_type(shutdown)
            .message("private detail")
            .build();
        let response = respond(
            state(),
            sglang(),
            Arc::new(ReplayEngine(vec![Annotated::from_err(failure)], false)),
            serde_json::json!({"input_ids":[1],"stream":streaming}),
            HeaderMap::new(),
        )
        .await;
        assert!(response.headers().get("retry-after").is_none());
        if streaming {
            let body = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let text = std::str::from_utf8(&body).unwrap();
            assert!(text.contains("\"code\":503"), "{text}");
        } else {
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        }
    }
}

/// The first decode worker streams one token, then reaches its shutdown deadline.
/// The replacement must see the delivered prefix and only the remaining budget.
#[tokio::test]
async fn native_generate_migrates_the_delivered_prefix_on_shutdown() {
    use dynamo_llm::migration::Migration;
    use dynamo_runtime::pipeline::Operator;

    struct Decoder;
    #[async_trait::async_trait]
    impl AsyncEngine<Input, Output, Error> for Decoder {
        async fn generate(&self, req: Input) -> Result<Output, Error> {
            let resumed = req.token_ids.len() > 1;
            let native_limit = req.extra_args.as_ref().unwrap()["sglang_tito"]["sampling_params"]["max_new_tokens"].as_u64().unwrap();
            assert_eq!(native_limit, if resumed { 1 } else { 2 });
            let chunk = if resumed {
                assert_eq!(&**req.token_ids, &[1, 5]);
                serde_json::json!({"output_ids":[6],"meta_info":{"prompt_tokens":2,"completion_tokens":1,"finish_reason":{"type":"length","length":1}}})
            } else {
                serde_json::json!({"output_ids":[5],"meta_info":{"prompt_tokens":1,"completion_tokens":1}})
            };
            let mut events = vec![Annotated::from_data(
                dynamo_sglang_generate::inspect(chunk, false)
                    .unwrap()
                    .output,
            )];
            if !resumed {
                events.push(Annotated::from_err(
                    DynamoError::builder()
                        .error_type(dynamo_runtime::error::ErrorType::Backend(
                            dynamo_runtime::error::BackendError::EngineShutdown,
                        ))
                        .message("worker drained")
                        .build(),
                ));
            }
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter(events)),
                req.context(),
            ))
        }
    }
    struct Routed(Arc<Migration>);
    #[async_trait::async_trait]
    impl AsyncEngine<Input, Output, Error> for Routed {
        async fn generate(&self, req: Input) -> Result<Output, Error> {
            self.0.generate(req, Arc::new(Decoder)).await
        }
    }
    for (limit, extra) in [
        (1, None),
        (0, None),
        (
            1,
            Some(("json_schema", serde_json::json!({"type":"object"}))),
        ),
    ] {
        let state = state();
        let route = Arc::new(Routed(Migration::new(
            limit,
            None,
            "test-model".into(),
            state.metrics_clone(),
        )));
        let mut payload = serde_json::json!({"model":"test-model","input_ids":[1],"sampling_params":{"max_new_tokens":2}});
        let replayable = extra.is_none() && limit > 0;
        if let Some((key, value)) = extra {
            payload["sampling_params"][key] = value;
        }
        let response = respond(state, sglang(), route, payload, HeaderMap::new()).await;
        if replayable {
            assert_eq!(response.status(), StatusCode::OK);
            let body = json(response).await;
            assert_eq!(body["output_ids"], serde_json::json!([5, 6]));
            assert_eq!(body["meta_info"]["completion_tokens"], 2);
            assert_eq!(body["meta_info"]["prompt_tokens"], 1);
            assert_eq!(body["meta_info"]["finish_reason"]["length"], 2);
        } else {
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        }
    }
}

#[path = "http/continuation.rs"]
mod continuation;
