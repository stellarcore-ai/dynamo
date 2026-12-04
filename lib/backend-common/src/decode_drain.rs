// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decode admission and graceful shutdown share a tracker so waiting for the
//! last request includes the admission queue and stream setup as well as output.

use std::{sync::Arc, time::Duration};

use dynamo_runtime::pipeline::{
    AsyncEngine, AsyncEngineContextProvider, Error, ManyOut, ResponseStream, ServerStreamingEngine,
    SingleIn,
};
use dynamo_runtime::protocols::annotated::Annotated;
use dynamo_runtime::protocols::maybe_error::MaybeError;
use futures::StreamExt;
use tokio_util::{sync::CancellationToken, task::TaskTracker};

use crate::{LLMEngineOutput, PreprocessedRequest, adapter::engine_shutdown_error};

type Output = Annotated<LLMEngineOutput>;
type DecodeEngine = ServerStreamingEngine<PreprocessedRequest, Output>;

#[derive(Clone, Default)]
pub(super) struct DecodeDrain {
    requests: TaskTracker,
    expired: CancellationToken,
}

impl DecodeDrain {
    pub(super) fn ingress(&self, engine: DecodeEngine) -> DecodeEngine {
        Arc::new(DecodeIngress {
            drain: self.clone(),
            engine,
        })
    }

    pub(super) fn close(&self) {
        self.requests.close();
    }

    pub(super) async fn wait(&self, budget: Duration) {
        self.close();
        if tokio::time::timeout(budget, self.requests.wait())
            .await
            .is_err()
        {
            tracing::warn!(
                remaining = self.requests.len(),
                "Decode drain deadline reached"
            );
            self.expired.cancel();
            // Give ingress a bounded part of the cleanup reserve to forward
            // typed shutdown errors before the runtime closes its transports.
            let _ = tokio::time::timeout(Duration::from_secs(1), self.requests.wait()).await;
        }
    }
}

struct DecodeIngress {
    drain: DecodeDrain,
    engine: DecodeEngine,
}

#[async_trait::async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Output>, Error> for DecodeIngress {
    async fn generate(&self, req: SingleIn<PreprocessedRequest>) -> Result<ManyOut<Output>, Error> {
        // Take the token first. If close races this check, the request is
        // either rejected or already counted by the shutdown waiter.
        let permit = self.drain.requests.token();
        if self.drain.requests.is_closed() {
            return Err(engine_shutdown_error().into());
        }
        let expired = self.drain.expired.clone();
        let mut stream = tokio::select! {
            biased;
            _ = expired.cancelled() => return Err(engine_shutdown_error().into()),
            result = self.engine.generate(req) => result?,
        };
        let ctx = stream.context();
        let output = async_stream::stream! {
            let _permit = permit;
            let mut terminal = false;
            loop {
                tokio::select! {
                    biased;
                    _ = expired.cancelled(), if !terminal => {
                        yield Annotated::from_err(engine_shutdown_error());
                        break;
                    }
                    next = stream.next() => match next {
                        Some(item) => {
                            terminal = item.is_error() || item.data.as_ref().is_some_and(|out| out.finish_reason.is_some());
                            yield item;
                        }
                        None => break,
                    }
                }
            }
        };
        Ok(ResponseStream::new(Box::pin(output), ctx))
    }
}
