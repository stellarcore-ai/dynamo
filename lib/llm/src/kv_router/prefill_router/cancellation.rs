// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, Weak};

use dynamo_runtime::engine::{AsyncEngineContext, EngineContextGuard};
use tokio_util::task::AbortOnDropHandle;

use crate::local_model::runtime_config::{
    DISAGG_PREFILL_CANCEL_ANYTIME_V1, DISAGG_PREFILL_KILL_V1,
};

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Forward {
    StopAndKill,
    KillOnly,
}

impl Forward {
    pub(super) fn for_worker(
        decode_supports_anytime: bool,
        prefill_supports: impl Fn(&str) -> bool,
    ) -> Option<Self> {
        if decode_supports_anytime && prefill_supports(DISAGG_PREFILL_CANCEL_ANYTIME_V1) {
            Some(Self::StopAndKill)
        } else if prefill_supports(DISAGG_PREFILL_KILL_V1) {
            Some(Self::KillOnly)
        } else {
            None
        }
    }

    pub(super) fn arm(
        self,
        client: Arc<dyn AsyncEngineContext>,
        prefill: Weak<dyn AsyncEngineContext>,
    ) -> Option<EngineContextGuard> {
        if client.is_killed() {
            prefill.upgrade()?.kill();
            return None;
        }
        let task = tokio::spawn(async move {
            if matches!(self, Self::StopAndKill) {
                client.stopped().await;
                if !client.is_killed() {
                    let Some(prefill) = prefill.upgrade() else {
                        return;
                    };
                    prefill.stop();
                }
            }
            client.killed().await;
            if let Some(prefill) = prefill.upgrade() {
                prefill.kill();
            }
        });
        Some(Arc::new(AbortOnDropHandle::new(task)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_runtime::pipeline::{AsyncEngineContextProvider, Context};

    #[test]
    fn graceful_stops_require_paired_support_and_hard_kills_require_prefill_support() {
        for decode_anytime in [false, true] {
            for prefill_anytime in [false, true] {
                for prefill_kill in [false, true] {
                    let actual = Forward::for_worker(decode_anytime, |cap| match cap {
                        DISAGG_PREFILL_CANCEL_ANYTIME_V1 => prefill_anytime,
                        DISAGG_PREFILL_KILL_V1 => prefill_kill,
                        _ => unreachable!(),
                    });
                    assert_eq!(
                        actual.is_some(),
                        (decode_anytime && prefill_anytime) || prefill_kill
                    );
                    assert_eq!(
                        actual == Some(Forward::StopAndKill),
                        decode_anytime && prefill_anytime
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn propagates_cancellation_observed_before_arming() {
        let parent = Context::new(()).context();
        parent.stop_generating();
        let child = Context::new(()).context();

        let _guard = Forward::StopAndKill.arm(parent, Arc::downgrade(&child));

        tokio::time::timeout(std::time::Duration::from_secs(1), child.stopped())
            .await
            .expect("prefill context missed an already-cancelled client");
    }

    #[tokio::test]
    async fn propagates_kill_after_arming() {
        let parent = Context::new(()).context();
        let child = Context::new(()).context();
        let _guard = Forward::StopAndKill.arm(parent.clone(), Arc::downgrade(&child));

        parent.kill();

        tokio::time::timeout(std::time::Duration::from_secs(1), child.killed())
            .await
            .expect("prefill context did not observe client kill");
    }

    #[tokio::test]
    async fn propagates_kill_after_stop() {
        let parent = Context::new(()).context();
        let child = Context::new(()).context();
        let _guard = Forward::StopAndKill.arm(parent.clone(), Arc::downgrade(&child));

        parent.stop_generating();
        tokio::time::timeout(std::time::Duration::from_secs(1), child.stopped())
            .await
            .expect("prefill context did not observe client stop");

        parent.kill();
        tokio::time::timeout(std::time::Duration::from_secs(1), child.killed())
            .await
            .expect("prefill context did not observe later client kill");
    }

    #[tokio::test(start_paused = true)]
    async fn sglang_prefill_observes_client_kill_without_a_paired_graceful_stop() {
        let parent = Context::new(()).context();
        let child = Context::new(()).context();
        // The native sidecar does not advertise the paired cancel-anytime contract.
        let _guard = Forward::KillOnly.arm(parent.clone(), Arc::downgrade(&child));
        parent.stop_generating();
        tokio::task::yield_now().await;
        assert!(!child.is_stopped());
        parent.kill();
        tokio::time::timeout(std::time::Duration::from_secs(1), child.killed())
            .await
            .expect("disconnect must kill the independent prefill request");
    }

    #[tokio::test]
    async fn a_disconnect_before_dispatch_is_observed_when_kill_forwarding_is_armed() {
        let parent = Context::new(()).context();
        let child = Context::new(()).context();
        parent.kill();
        assert!(
            Forward::KillOnly
                .arm(parent, Arc::downgrade(&child))
                .is_none()
        );
        assert!(child.is_killed());
    }

    #[tokio::test]
    async fn dropping_guard_releases_contexts_without_cancelling_prefill() {
        let parent_context = Context::new(());
        let parent = parent_context.context();
        let parent_weak = Arc::downgrade(&parent);
        let child = Context::new(()).context();
        let guard = Forward::StopAndKill.arm(parent.clone(), Arc::downgrade(&child));

        drop(guard);
        drop(parent_context);
        drop(parent);
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while parent_weak.upgrade().is_some() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("aborted watcher retained the client context");

        assert!(!child.is_stopped());
    }
}
