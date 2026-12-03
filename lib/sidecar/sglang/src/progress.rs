// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Duration,
};

use serde::Deserialize;
use tokio::time::Instant;
use tokio_util::{sync::CancellationToken, task::TaskTracker};

use crate::{
    client::{self, Client},
    proto::GetLoadRequest,
};

#[derive(Clone, Default)]
pub(super) struct PrefillProgress(Arc<Mutex<Option<Instant>>>);

#[derive(Deserialize)]
struct RankProgress {
    dp_rank: u32,
    total_prefill_uncached_tokens: u64,
}

fn rank_counters(json: &str) -> Option<HashMap<u32, u64>> {
    let ranks: Vec<RankProgress> = serde_json::from_str(json).ok()?;
    let mut counters = HashMap::with_capacity(ranks.len());
    for rank in ranks {
        if counters
            .insert(rank.dp_rank, rank.total_prefill_uncached_tokens)
            .is_some()
        {
            return None;
        }
    }
    Some(counters)
}

impl PrefillProgress {
    pub(super) fn advanced_since(&self, started: Instant) -> bool {
        self.0
            .lock()
            .unwrap()
            .is_some_and(|before| before >= started)
    }

    pub(super) async fn monitor(
        self,
        mut client: Client,
        requests: TaskTracker,
        cancel: CancellationToken,
    ) {
        // One bounded control RPC per active prefill engine per second,
        // independent of the number of requests waiting for their first token.
        let mut previous: Option<(Instant, HashMap<u32, u64>)> = None;
        loop {
            tokio::select! {
                _ = cancel.cancelled() => return,
                _ = tokio::time::sleep(Duration::from_secs(1)) => {}
            }
            if requests.is_empty() {
                previous = None;
                continue;
            }
            let sampled = Instant::now();
            let load = client::rpc_with_deadline(
                "GetLoad",
                sampled + Duration::from_millis(250),
                client.get_load(GetLoadRequest { dp_rank: None }),
            )
            .await;
            let Some(now) = load
                .ok()
                .and_then(|r| rank_counters(&r.into_inner().json_info))
            else {
                previous = None;
                continue;
            };
            if let Some((before, old)) = &previous
                && now
                    .iter()
                    .any(|(rank, n)| old.get(rank).is_some_and(|last| n > last))
            {
                // Both observations must belong to the attempt. A nonzero
                // historical counter or the arrival of a new rank proves nothing.
                *self.0.lock().unwrap() = Some(*before);
            }
            previous = Some((sampled, now));
        }
    }
}
