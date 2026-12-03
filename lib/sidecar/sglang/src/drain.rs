// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Deserialize;

#[derive(Deserialize)]
struct RankLoad {
    dp_rank: u32,
    num_running_reqs: u64,
    num_waiting_reqs: u64,
    disaggregation: PrefillLoad,
    queues: Queues,
}

#[derive(Deserialize)]
struct PrefillLoad {
    mode: String,
    prefill_bootstrap_queue_reqs: u64,
    prefill_inflight_queue_reqs: u64,
}

#[derive(Deserialize)]
struct Queues {
    grammar: u64,
    paused: u64,
}

/// GetLoad(None) returns a snapshot per DP rank. Incomplete or incompatible
/// snapshots cannot prove the engine is idle.
pub(crate) fn prefill_is_idle(json: &str, dp_ranks: u32) -> Option<bool> {
    let mut ranks: Vec<RankLoad> = serde_json::from_str(json).ok()?;
    if dp_ranks == 0 || ranks.len() != dp_ranks as usize {
        return None;
    }
    ranks.sort_unstable_by_key(|rank| rank.dp_rank);
    if ranks
        .iter()
        .enumerate()
        .any(|(i, rank)| rank.dp_rank as usize != i || rank.disaggregation.mode != "prefill")
    {
        return None;
    }
    Some(ranks.iter().all(|rank| {
        rank.num_running_reqs == 0
            && rank.num_waiting_reqs == 0
            && rank.queues.grammar == 0
            && rank.queues.paused == 0
            && rank.disaggregation.prefill_bootstrap_queue_reqs == 0
            && rank.disaggregation.prefill_inflight_queue_reqs == 0
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_complete_idle_rank_snapshots_allow_cleanup() {
        let idle = json!({
            "dp_rank": 0, "num_running_reqs": 0, "num_waiting_reqs": 0,
            "queues": {"paused": 0, "grammar": 0},
            "disaggregation": {"mode": "prefill", "prefill_bootstrap_queue_reqs": 0, "prefill_inflight_queue_reqs": 0}
        });
        let mut second = idle.clone();
        second["dp_rank"] = json!(1);
        assert_eq!(
            prefill_is_idle(&json!([second, idle]).to_string(), 2),
            Some(true)
        );
        for counter in [
            "/num_running_reqs",
            "/num_waiting_reqs",
            "/queues/paused",
            "/queues/grammar",
            "/disaggregation/prefill_bootstrap_queue_reqs",
            "/disaggregation/prefill_inflight_queue_reqs",
        ] {
            let mut busy = second.clone();
            *busy.pointer_mut(counter).unwrap() = json!(1);
            assert_eq!(
                prefill_is_idle(&json!([idle, busy]).to_string(), 2),
                Some(false)
            );
        }
        for invalid in [
            json!([idle]),
            json!([idle, idle]),
            json!([second, {}]),
            json!([]),
        ] {
            assert_eq!(prefill_is_idle(&invalid.to_string(), 2), None);
        }
    }
}
