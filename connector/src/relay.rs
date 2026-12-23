//! Carries the agent's calls to the service: several at a time, each on its own.

use std::collections::HashMap;
use std::sync::Arc;

use tokio::sync::mpsc::Receiver;
use tokio::task::{self, AbortHandle, JoinError, JoinSet};

use crate::agent_protocol::{self, Action, Call, Id, Request, Server};
use crate::launcher::Launcher;
use crate::service_client::{Failure, ServiceClient};
use crate::service_protocol::{self, Session};
use crate::stdio::Output;

const MAX_STARTS: u32 = 2;

pub struct Relay {
    server: Server,
    upstream: Arc<Upstream>,
}

struct Upstream {
    session: Session,
    client: ServiceClient,
    launcher: Launcher,
}

/// The calls the agent still expects an answer to.
#[derive(Default)]
struct InFlight {
    tasks: JoinSet<String>,
    calls: HashMap<task::Id, (Id, AbortHandle)>,
}

impl Relay {
    pub fn new(
        server: Server,
        session: Session,
        client: ServiceClient,
        launcher: Launcher,
    ) -> Self {
        let upstream = Arc::new(Upstream { session, client, launcher });
        Self { server, upstream }
    }

    /// Serve the agent until it closes stdin.
    pub async fn serve(&self, mut lines: Receiver<Vec<u8>>, output: &Output) {
        let mut in_flight = InFlight::default();
        loop {
            tokio::select! {
                line = lines.recv() => match line {
                    Some(line) => self.handle(&line, &mut in_flight, output),
                    None => break,
                },
                Some(finished) = in_flight.tasks.join_next_with_id() => {
                    in_flight.settle(finished, output);
                }
            }
        }
        while let Some(finished) = in_flight.tasks.try_join_next_with_id() {
            in_flight.settle(finished, output);
        }
        for (id, _) in in_flight.calls.values() {
            output.write(agent_protocol::cut_off(id));
        }
    }

    fn handle(&self, line: &[u8], in_flight: &mut InFlight, output: &Output) {
        match agent_protocol::read(line, &self.server) {
            Action::Answer(answer) => output.write(answer),
            Action::Forward(call) => in_flight.begin(self.upstream.clone(), call),
            Action::Cancel(id) => in_flight.cancel(&id),
            Action::Ignore => {}
        }
    }
}

impl InFlight {
    fn begin(&mut self, upstream: Arc<Upstream>, call: Call) {
        let id = call.id.clone();
        let handle = self.tasks.spawn(async move {
            let answer = upstream.ask(&call).await;
            answer.unwrap_or_else(|reason| agent_protocol::failure(&call, &reason))
        });
        self.calls.insert(handle.id(), (id, handle));
    }

    /// Drop the call. The agent expects no answer to it any more, so none is sent.
    fn cancel(&mut self, id: &Id) {
        self.calls.retain(|_, (known, handle)| {
            let cancelled = known == id;
            if cancelled {
                handle.abort();
            }
            !cancelled
        });
    }

    fn settle(&mut self, finished: Result<(task::Id, String), JoinError>, output: &Output) {
        // A cancelled call is no longer known, even if its answer was ready by then.
        if let Ok((task, answer)) = finished
            && self.calls.remove(&task).is_some()
        {
            output.write(answer);
        }
    }
}

impl Upstream {
    /// The service's answer, or one short sentence about why there is none.
    async fn ask(&self, call: &Call) -> Result<String, String> {
        let request = service_protocol::request(&call.request, &self.session);
        let mut starts = 0;
        let mut may_repeat = matches!(call.request, Request::ListTools { .. });
        let response = loop {
            match self.client.post(&request).await {
                Ok(response) => break response,
                // Nothing was sent, so sending it once more is safe for any request.
                Err(Failure::NotSent { .. }) if starts < MAX_STARTS => {
                    starts += 1;
                    self.launcher.start().await?;
                }
                // The service may have carried the request out. Only reading the list of
                // tools is harmless to do twice.
                Err(Failure::Lost) if may_repeat => may_repeat = false,
                Err(failure) => return Err(failure.to_string()),
            }
        };
        service_protocol::answer(call, &response.body, response.is_event_stream)
            .ok_or_else(|| self.client.unexpected(Some(response.status)).to_string())
    }
}
