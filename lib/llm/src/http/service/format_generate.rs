// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine-native `POST`/`PUT /generate`, in a pluggable [`GenerateFormat`].
//!
//! The format owns every request and response field: it builds the routed
//! request and joins the worker's outputs into client responses. This adapter routes, dispatches, streams, and accounts.

use std::sync::Arc;

use axum::{
    Json, Router,
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::post,
};
use dynamo_runtime::error::DynamoError;
use dynamo_runtime::pipeline::{AsyncEngineContext, AsyncEngineContextProvider, Context};
use futures::{FutureExt, Stream, StreamExt, pin_mut};
use serde_json::Value;
use tokio::time::Instant;
use tracing::Instrument;

use super::disconnect::{
    ConnectionHandle, create_connection_monitor, monitor_for_disconnects_with_error,
};
use super::metrics::{CancellationLabels, ErrorType, HttpQueueGuard, ResponseMetricCollector};
use super::openai::{
    check_ready, get_body_limit, get_or_create_request_id, preprocessed_context_from_headers,
    ready_model,
};
use super::{RouteDoc, service_v2};
use crate::generate_format::{
    Bound, ClientError, ClientRequest, ErrorPhase, GenerateExchange, Opened, SharedFormat, Worker,
    WorkerError,
};
use crate::protocols::Annotated;
use crate::protocols::common::llm_backend::{LLMEngineOutput, PreprocessedRequest};
use crate::protocols::common::timing::RequestTracker;
use crate::protocols::response_merge::PREFILL_OUTPUT_ANNOTATION;

pub(super) const DEFAULT_PATH: &str = "/generate";

struct GenerateRoute {
    state: Arc<service_v2::State>,
    format: SharedFormat,
}

pub fn router(
    state: Arc<service_v2::State>,
    path: Option<String>,
    format: SharedFormat,
) -> (Vec<RouteDoc>, Router) {
    let path = path.unwrap_or_else(|| DEFAULT_PATH.to_string());
    let mut docs = vec![RouteDoc::new(axum::http::Method::POST, &path)];
    let mut methods = post(handler);
    if format.supports_put() {
        docs.push(RouteDoc::new(axum::http::Method::PUT, &path));
        methods = methods.put(handler);
    }
    let router = Router::new()
        .route(&path, methods)
        .layer(axum::extract::DefaultBodyLimit::max(get_body_limit()))
        .with_state(Arc::new(GenerateRoute { state, format }));
    (docs, router)
}

const CANCELLED: StatusCode = match StatusCode::from_u16(499) {
    Ok(status) => status,
    Err(_) => StatusCode::BAD_REQUEST,
};

fn error_response(format: &SharedFormat, status: StatusCode, message: &str) -> Response {
    (status, Json(format.error_body(status, message))).into_response()
}

fn worker_error_response(format: &SharedFormat, error: &WorkerError) -> Response {
    let response = (error.status, Json(format.worker_error_body(error))).into_response();
    super::error::with_retry_after(response, error.kind == ErrorType::Overload)
}

fn client_error(format: &SharedFormat, error: ClientError) -> Response {
    error
        .response
        .map(|response| *response)
        .unwrap_or_else(|| error_response(format, error.status, &error.message))
}

fn stream_error(
    format: &SharedFormat,
    error: &(dyn std::error::Error + 'static),
) -> (ErrorType, String) {
    let failure = match error
        .source()
        .and_then(|cause| cause.downcast_ref::<DispatchFailure>())
    {
        Some(open) => format.worker_error(open.0.as_ref(), ErrorPhase::Dispatch),
        None => format.worker_error(error, ErrorPhase::Stream { cancelled: false }),
    };
    let mut body = format.worker_error_body(&failure);
    if failure.kind == ErrorType::Unavailable
        && super::error::find_canonical_error_in_chain(error)
            .is_some_and(|error| error.reason().as_str() == "backend.engine_shutdown")
        && let Some(object) = body
            .get_mut("error")
            .and_then(serde_json::Value::as_object_mut)
    {
        // HTTP headers are already committed; carry the shutdown status in the SSE error.
        object.insert(
            "code".into(),
            serde_json::Value::from(failure.status.as_u16()),
        );
    }
    let body = body.to_string();
    (worker_metric_kind(failure.kind, error), body)
}

// Native formats own their wire errors. Attribute a request deadline independently
// of whether the format exposes it as a generic 5xx.
fn worker_metric_kind(kind: ErrorType, error: &(dyn std::error::Error + 'static)) -> ErrorType {
    if matches!(kind, ErrorType::Internal | ErrorType::Unavailable)
        && super::metrics::request_hit_engine_deadline(error)
    {
        ErrorType::ResponseTimeout
    } else {
        kind
    }
}

fn adapt_openai_error(format: &SharedFormat, response: super::openai::ErrorResponse) -> Response {
    if response.1.is_departed_model() {
        let mut body = format.error_body(response.0, response.1.message());
        if let Some(error) = body.get_mut("error").and_then(Value::as_object_mut) {
            error.insert(
                "type".into(),
                super::openai::ErrorMessage::DEPARTED_MODEL_TYPE.into(),
            );
        }
        return (response.0, Json(body)).into_response();
    }
    let error = ClientError {
        status: response.0,
        message: response.1.message().to_string(),
        response: Some(Box::new(response.into_response())),
    };
    client_error(format, format.frontend_error(error))
}

async fn run_until_killed<T>(
    context: &dyn AsyncEngineContext,
    operation: impl std::future::Future<Output = T>,
) -> Option<T> {
    tokio::pin!(operation);
    tokio::select! {
        biased;
        result = &mut operation => Some(result),
        _ = context.killed() => None,
    }
}

/// Metrics adapter for the raw engine stream used by `/inference/v1/generate`.
///
/// Unlike the OpenAI text endpoints, Generate deliberately bypasses the
/// tokenizer/postprocessor pipeline that emits `LLMMetricAnnotation`. Its
/// token IDs are already rendered, so observe the same response metrics from
/// the raw token deltas while leaving tokenizer and media metrics untouched.
struct GenerateMetricCollector {
    response: ResponseMetricCollector,
    http_queue: Option<HttpQueueGuard>,
    tracker: Arc<RequestTracker>,
    input_tokens: usize,
    output_tokens: usize,
    worker_info_observed: bool,
}

impl GenerateMetricCollector {
    fn new(
        response: ResponseMetricCollector,
        http_queue: HttpQueueGuard,
        tracker: Arc<RequestTracker>,
        input_tokens: usize,
    ) -> Self {
        Self {
            response,
            http_queue: Some(http_queue),
            tracker,
            input_tokens,
            output_tokens: 0,
            worker_info_observed: false,
        }
    }

    /// Copy routed worker labels once, after the tracker has populated them.
    fn observe_worker_info(&mut self) {
        if self.worker_info_observed {
            return;
        }

        let Some(worker) = self.tracker.get_worker_info() else {
            return;
        };
        self.response.set_worker_info(
            worker.prefill_worker_id,
            worker.prefill_dp_rank,
            self.tracker.prefill_worker_type().map(String::from),
            worker.decode_worker_id,
            worker.decode_dp_rank,
            self.tracker.decode_worker_type().map(String::from),
        );
        self.worker_info_observed = true;
    }

    fn observe(&mut self, annotated: &mut Annotated<LLMEngineOutput>) {
        let Some(output) = annotated.data.as_mut() else {
            return;
        };

        if let Some(routing_data) = output.routing_data.take() {
            self.tracker.ingest_routing_data(routing_data);
        }

        self.observe_worker_info();

        let cached_tokens = output
            .completion_usage
            .as_ref()
            // Ignore usage that does not match the client's prompt and let
            // the RequestTracker fallback run on drop.
            .filter(|usage| usage.prompt_tokens as usize == self.input_tokens)
            .and_then(|usage| usage.prompt_tokens_details.as_ref())
            .and_then(|details| details.cached_tokens)
            .map(|tokens| tokens as usize);
        self.response.observe_cached_tokens(cached_tokens);

        // Worker outputs contain newly generated token deltas.
        let chunk_tokens = output.token_ids.len();
        self.output_tokens += chunk_tokens;
        self.response.observe_current_osl(self.output_tokens);
        if self.response.is_first_token()
            && chunk_tokens > 0
            && let Some(guard) = self.http_queue.take()
        {
            drop(guard);
        }
        self.response
            .observe_response(self.input_tokens, chunk_tokens);
    }
}

impl Drop for GenerateMetricCollector {
    fn drop(&mut self) {
        // Matching backend usage is authoritative when present. The response
        // collector latches it during streaming; this logical-request router
        // estimate fills missing or mismatched usage.
        self.response
            .observe_cached_tokens(self.tracker.cached_tokens());
    }
}

async fn handler(
    State(route): State<Arc<GenerateRoute>>,
    headers: HeaderMap,
    body: Result<Bytes, axum::extract::rejection::BytesRejection>,
) -> Response {
    let GenerateRoute { state, format } = route.as_ref();
    let body = match body {
        Ok(body) => body,
        Err(error) => return client_error(format, format.body_error(error, &headers)),
    };
    // Server-minted: in-flight state is keyed on it. The format's client-facing
    // ID is correlation only.
    let request_id = get_or_create_request_id(&headers);
    let Opened {
        request_id: public_request_id,
        stream: streaming,
        model,
        input_tokens,
        validation,
        bind,
    } = match format.open(ClientRequest {
        body: &body,
        headers: &headers,
        default_request_id: &request_id,
    }) {
        Ok(opened) => opened,
        Err(error) => return client_error(format, error),
    };
    // `Opened` owns the parsed request; don't hold the wire body through dispatch.
    drop(body);
    let capability = format.capability();
    let model = match model {
        Some(model) => Ok(state.manager().resolve_canonical_name(&model)),
        None => {
            let mut models = state.manager().implicit_generate_models(capability);
            match models.len() {
                1 => Ok(models.remove(0)),
                0 => Err((
                    StatusCode::NOT_FOUND,
                    "no generate-capable model is registered",
                )),
                _ => Err((StatusCode::BAD_REQUEST, format.ambiguous_model_message())),
            }
        }
    };
    let metric_model = model
        .as_ref()
        .ok()
        .map(|model| state.manager().metric_model_for(model))
        .unwrap_or(crate::discovery::UNKNOWN_METRIC_MODEL);
    let tracker = Arc::new(RequestTracker::new());
    tracker.record_isl(input_tokens, None);
    let dispatch_span = tracing::info_span!(
        target: "request_span", "generate", request_id = %request_id,
        x_request_id = %public_request_id, model = %metric_model,
        input_tokens = tracing::field::Empty, output_tokens = tracing::field::Empty,
        ttft_ms = tracing::field::Empty, avg_itl_ms = tracing::field::Empty,
        prefill_worker_id = tracing::field::Empty, decode_worker_id = tracing::field::Empty,
    );
    let (mut inflight_guard, collector) = dispatch_span.in_scope(|| {
        let inflight = state.metrics_clone().create_inflight_guard(
            metric_model,
            super::metrics::Endpoint::Generate,
            streaming,
            &request_id,
        );
        // Generate prompts are already tokenized; count them before any output.
        inflight.request_metrics().add_input_tokens(input_tokens);
        let collector = GenerateMetricCollector::new(
            inflight.response_collector(),
            state.metrics_clone().create_http_queue_guard(metric_model),
            tracker.clone(),
            input_tokens,
        );
        (inflight, collector)
    });
    let mut reject = |response: Response| {
        inflight_guard.mark_error(match response.status() {
            StatusCode::NOT_FOUND => ErrorType::NotFound,
            StatusCode::NOT_IMPLEMENTED => ErrorType::NotImplemented,
            StatusCode::TOO_MANY_REQUESTS => ErrorType::Overload,
            StatusCode::SERVICE_UNAVAILABLE => ErrorType::Unavailable,
            status if status.as_u16() == 499 => ErrorType::Cancelled,
            status if status.as_u16() == 529 => ErrorType::Overload,
            status if status.is_client_error() => ErrorType::Validation,
            _ => ErrorType::Internal,
        });
        response
    };
    if let Err(response) = check_ready(state) {
        return reject(adapt_openai_error(format, response));
    }
    if let Err(error) = validation {
        return reject(client_error(format, error));
    }
    let model = match model {
        Ok(model) => model,
        Err((status, message)) => return reject(error_response(format, status, message)),
    };
    let selected = match ready_model(
        state,
        &model,
        crate::discovery::InferenceEndpoint::Generate(capability),
    ) {
        Ok(Some(selected)) => selected,
        Ok(None) => {
            return reject(error_response(
                format,
                StatusCode::NOT_FOUND,
                &format!("Model not found: {model}"),
            ));
        }
        Err(response) => return reject(adapt_openai_error(format, response)),
    };
    let selection = match selected.get_generate_engine_for_capability_with_routing(capability) {
        Ok(selection) => selection,
        Err(error) => {
            let status = match error {
                crate::discovery::ModelManagerError::ModelUnavailable(_) => {
                    StatusCode::SERVICE_UNAVAILABLE
                }
                _ => StatusCode::NOT_FOUND,
            };
            return reject(error_response(format, status, &error.to_string()));
        }
    };
    let worker = Worker {
        model: &model,
        kv_cache_block_size: selection.kv_cache_block_size,
        lora_name: selection.lora_name.as_deref(),
        tower_connector_lora_enabled: selection.tower_connector_lora_enabled,
    };
    let Bound {
        mut request,
        mut exchange,
    } = match bind(&worker) {
        Ok(bound) => bound,
        Err(error) => return reject(client_error(format, error)),
    };
    use crate::generate_format::ReplayPolicy;
    request.replay_policy = format
        .replay(&request)
        .map_or(ReplayPolicy::Disabled, |mut replay| {
            exchange.configure_replay(&request, selection.tokenizer.as_ref(), &mut replay);
            ReplayPolicy::Native(replay)
        });
    request.tracker = Some(tracker.clone());
    let context: Context<PreprocessedRequest> =
        match preprocessed_context_from_headers(request, request_id.clone(), &headers) {
            Ok(context) => context,
            Err(response) => return reject(adapt_openai_error(format, response)),
        };
    let cancellation_labels = CancellationLabels {
        model: state.manager().metric_model_for(&model).to_string(),
        endpoint: super::metrics::Endpoint::Generate.to_string(),
        request_type: if streaming { "streaming" } else { "unary" }.to_string(),
    };
    let (mut connection_handle, stream_handle) = create_connection_monitor(
        context.context(),
        Some(state.metrics_clone()),
        cancellation_labels,
    )
    .await;

    let dispatch = Dispatch {
        inflight_guard,
        collector,
        request_id,
        model,
        state: state.clone(),
        stream_handle,
        streaming,
        exchange,
        format: format.clone(),
    };
    let response = match tokio::spawn(
        dispatch
            .run(selection.engine, context)
            .instrument(dispatch_span),
    )
    .await
    {
        Ok(response) => response,
        Err(error) => {
            tracing::error!(%error, "generate dispatch task panicked");
            let status = StatusCode::INTERNAL_SERVER_ERROR;
            error_response(format, status, "internal server error")
        }
    };

    connection_handle.disarm();
    response
}

/// Feed one worker item to the exchange.
fn feed(
    exchange: &mut dyn GenerateExchange,
    delta: Annotated<LLMEngineOutput>,
    emit: &mut dyn FnMut(&Value),
) -> Result<(), DynamoError> {
    let prefill = delta.event.as_deref() == Some(PREFILL_OUTPUT_ANNOTATION);
    match delta.into_data()? {
        Some(output) => exchange.chunk(output, prefill, emit),
        None => Ok(()),
    }
}

/// Streaming: each client chunk as one SSE event.
fn events(
    stream: impl Stream<Item = Annotated<LLMEngineOutput>>,
    mut exchange: Box<dyn GenerateExchange>,
) -> impl Stream<Item = Result<Event, axum::Error>> {
    async_stream::try_stream! {
        pin_mut!(stream);
        let mut out = Vec::new();
        let mut buffer = Vec::new();
        let mut render = |value: &Value| {
            buffer.clear();
            serde_json::to_writer(&mut buffer, value).map_err(axum::Error::new)?;
            let json = std::str::from_utf8(&buffer).map_err(axum::Error::new)?;
            Ok::<_, axum::Error>(Event::default().data(json))
        };
        while let Some(delta) = stream.next().await {
            feed(exchange.as_mut(), delta, &mut |value| {
                out.push(render(value));
            }).map_err(axum::Error::new)?;
            for event in out.drain(..) {
                yield event?;
            }
        }
        if let Some(last) = exchange.finish().map_err(axum::Error::new)? {
            yield render(&last)?;
        }
    }
}

/// A single deadline covers both the dispatch handshake and the first visible
/// event. Expiration leaves the pinned operation available to the SSE body.
async fn within_window<F: std::future::Future>(
    deadline: Option<Instant>,
    work: F,
) -> Option<F::Output> {
    match deadline {
        Some(end) if end <= Instant::now() => work.now_or_never(),
        Some(end) => tokio::time::timeout_at(end, work).await.ok(),
        None => Some(work.await),
    }
}

#[derive(Debug, thiserror::Error)]
#[error("native generate dispatch failed: {0}")]
struct DispatchFailure(#[source] anyhow::Error);

fn native_sse(
    stream: impl Stream<Item = Result<Event, axum::Error>> + Send + 'static,
    context: Arc<dyn AsyncEngineContext>,
    guard: super::metrics::InflightGuard,
    handle: ConnectionHandle,
    format: SharedFormat,
    state: &service_v2::State,
) -> Response {
    let stream = monitor_for_disconnects_with_error(stream, context, guard, handle, move |error| {
        stream_error(&format, error)
    });
    let mut response = Sse::new(stream);
    if let Some(interval) = state.sse_keep_alive() {
        response = response.keep_alive(KeepAlive::default().interval(interval));
    }
    response.into_response()
}

struct Dispatch {
    inflight_guard: super::metrics::InflightGuard,
    collector: GenerateMetricCollector,
    request_id: String,
    model: String,
    state: Arc<service_v2::State>,
    stream_handle: ConnectionHandle,
    streaming: bool,
    exchange: Box<dyn GenerateExchange>,
    format: SharedFormat,
}

impl Dispatch {
    async fn run(
        self,
        engine: crate::types::openai::generate::GenerateStreamingEngine,
        context: Context<PreprocessedRequest>,
    ) -> Response {
        let Self {
            mut inflight_guard,
            mut collector,
            request_id,
            model,
            state,
            stream_handle,
            streaming,
            mut exchange,
            format,
        } = self;
        let cancelled = |inflight_guard: &mut super::metrics::InflightGuard| {
            inflight_guard.mark_error(ErrorType::Cancelled);
            error_response(&format, CANCELLED, "request was cancelled")
        };
        let request_context = context.context();
        use service_v2::BackendErrorCheck;
        let check = state.streaming_backend_error_check();
        let deadline = match (streaming, check) {
            (true, BackendErrorCheck::Skip) => Some(Instant::now()),
            (true, BackendErrorCheck::Bounded(window)) => Some(Instant::now() + window),
            _ => None,
        };
        let mut opening = Box::pin(async move { engine.generate(context).await });
        let Some(opened) = run_until_killed(
            request_context.as_ref(),
            within_window(deadline, &mut opening),
        )
        .await
        else {
            return cancelled(&mut inflight_guard);
        };
        let Some(generate_result) = opened else {
            // The dispatch itself can wait for PD routing/admission. Move the
            // same future into the body so keep-alives can run during that wait.
            let late_state = state.clone();
            let late_format = format.clone();
            let stream = async_stream::try_stream! {
                let worker = opening.await.map_err(|err| {
                    if late_format.worker_error(err.as_ref(), ErrorPhase::Dispatch).kind == ErrorType::Overload {
                        late_state.metrics_clone().inc_rejection(&model, super::metrics::Endpoint::Generate);
                    }
                    axum::Error::new(DispatchFailure(err))
                })?;
                let worker_ctx = worker.context();
                let worker = worker.map(move |mut item| { collector.observe(&mut item); item });
                let mut output = Box::pin(events(worker, exchange));
                loop {
                    match run_until_killed(worker_ctx.as_ref(), output.next()).await {
                        Some(Some(item)) => yield item?,
                        Some(None) => break,
                        None => Err(axum::Error::new(DynamoError::builder()
                            .class(dynamo_runtime::error::ErrorClass::Cancelled).build()))?,
                    }
                }
            };
            return native_sse(
                stream,
                request_context,
                inflight_guard,
                stream_handle,
                format,
                &state,
            );
        };
        if request_context.is_killed() {
            return cancelled(&mut inflight_guard);
        }
        let stream = match generate_result {
            Ok(stream) => stream,
            Err(error) => {
                let failure = format.worker_error(error.as_ref(), ErrorPhase::Dispatch);
                if request_context.is_killed()
                    || (failure.kind != ErrorType::Overload && failure.status == CANCELLED)
                {
                    return cancelled(&mut inflight_guard);
                }
                let response = worker_error_response(&format, &failure);
                let error_type = if failure.kind == ErrorType::Overload {
                    // Pre-stream rejections count as unavailable, with a rejection metric.
                    state
                        .metrics_clone()
                        .inc_rejection(&model, super::metrics::Endpoint::Generate);
                    ErrorType::Unavailable
                } else {
                    worker_metric_kind(failure.kind, error.as_ref())
                };
                if error_type == ErrorType::Internal {
                    tracing::error!(%request_id, error = %format!("{error:#}"), "generate engine call failed");
                } else {
                    tracing::warn!(%request_id, error = %format!("{error:#}"), "generate request failed before streaming");
                }
                inflight_guard.mark_error(error_type);
                return response;
            }
        };

        let engine_context = stream.context();
        let stream = stream.map(move |mut item| {
            collector.observe(&mut item);
            item
        });
        if !streaming {
            let fold = async {
                pin_mut!(stream);
                while let Some(delta) = stream.next().await {
                    feed(exchange.as_mut(), delta, &mut |_| {})?;
                }
                exchange.finish()?.ok_or_else(|| {
                    DynamoError::msg("the generate format returned no unary response")
                })
            };
            return match run_until_killed(request_context.as_ref(), fold).await {
                Some(Ok(response))
                    if !request_context.is_killed() && !engine_context.is_killed() =>
                {
                    inflight_guard.mark_ok();
                    Json(response).into_response()
                }
                Some(Err(error)) => {
                    let failure = format.worker_error(
                        &error,
                        ErrorPhase::Stream {
                            cancelled: request_context.is_killed() || engine_context.is_killed(),
                        },
                    );
                    if failure.kind == ErrorType::Internal {
                        tracing::error!(%request_id, %error, "generate stream failed");
                    }
                    let response = worker_error_response(&format, &failure);
                    inflight_guard.mark_error(worker_metric_kind(failure.kind, &error));
                    response
                }
                _ => cancelled(&mut inflight_guard),
            };
        }
        // Native workers can validate PD input length after opening the backend
        // stream. Ignore internal handoff annotations until the first client event.
        let mut stream = Box::pin(events(stream, exchange));
        let first = if check == BackendErrorCheck::Skip {
            None
        } else {
            let first = async {
                match super::disconnect::backend_stream_timeout() {
                    Some(limit) => tokio::time::timeout(limit, stream.next()).await,
                    None => Ok(stream.next().await),
                }
            };
            let result = tokio::select! {
                biased;
                result = run_until_killed(request_context.as_ref(), within_window(deadline, first)) => result,
                _ = engine_context.killed() => None,
            };
            match result {
                None => return cancelled(&mut inflight_guard),
                Some(None) => None,
                Some(Some(Ok(event))) => event,
                Some(Some(Err(_))) => {
                    engine_context.kill();
                    inflight_guard.mark_error(ErrorType::ResponseTimeout);
                    return error_response(
                        &format,
                        StatusCode::GATEWAY_TIMEOUT,
                        "backend response timed out",
                    );
                }
            }
        };
        if let Some(Err(error)) = &first {
            let failure = format.worker_error(
                error,
                ErrorPhase::Stream {
                    cancelled: request_context.is_killed() || engine_context.is_killed(),
                },
            );
            if failure.kind == ErrorType::Validation {
                inflight_guard.mark_error(ErrorType::Validation);
                return worker_error_response(&format, &failure);
            }
        }
        let stream = futures::stream::iter(first).chain(stream);
        native_sse(
            stream,
            engine_context,
            inflight_guard,
            stream_handle,
            format,
            &state,
        )
    }
}

#[cfg(test)]
mod tests;
