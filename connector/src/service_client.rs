//! One HTTP request to the service, over a connection of its own.
//!
//! A new connection each time makes it certain whether a request has reached the service:
//! either the connection never opened, or it did and the request may have been carried out.

use std::fmt;
use std::io::{Error, ErrorKind};
use std::pin::Pin;
use std::task::{Context, Poll, ready};
use std::time::Duration;

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::StatusCode;
use hyper::client::conn::http1;
use hyper::header::{ACCEPT, CONTENT_TYPE, HOST};
use hyper::rt::ReadBufCursor;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio::task::JoinSet;
use tokio::time::timeout;

use crate::agent_protocol::MODERN_VERSION;
use crate::service_protocol::ServiceRequest;

const CONNECT_LIMIT: Duration = Duration::from_secs(10);
/// How long the service may stay silent. It sends a ping every 15 s while a call runs.
const SILENCE_LIMIT: Duration = Duration::from_secs(300);
const READ_SIZE: usize = 8 * 1024;

pub struct ServiceClient {
    host: String,
    port: u16,
    address: String,
}

pub struct Response {
    pub status: u16,
    pub is_event_stream: bool,
    pub body: Vec<u8>,
}

#[derive(Debug)]
pub enum Failure {
    /// The connection did not open, so nothing was sent.
    NotSent {
        address: String,
        reason: String,
    },
    /// The connection broke before the whole answer arrived.
    Lost,
    Silent,
    TooLarge,
    /// What answered is no KeepClue service, or not one of this age.
    Unexpected {
        address: String,
        status: Option<u16>,
    },
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSent { address, reason } => {
                write!(f, "Cannot connect to the KeepClue service at {address}: {reason}.")
            }
            Self::Lost => {
                f.write_str("Connection to the KeepClue service was lost before it answered.")
            }
            Self::Silent => {
                let seconds = SILENCE_LIMIT.as_secs();
                write!(f, "KeepClue service did not answer within {seconds} s.")
            }
            Self::TooLarge => f.write_str("Request is too large for the KeepClue service."),
            Self::Unexpected { address, status: Some(status) } => {
                write!(f, "Unexpected answer from {address} (HTTP {status}).")
            }
            Self::Unexpected { address, status: None } => {
                write!(f, "Unexpected answer from {address} (not HTTP).")
            }
        }
    }
}

impl ServiceClient {
    pub fn new(host: &str, port: u16) -> Self {
        let address =
            if host.contains(':') { format!("[{host}]:{port}") } else { format!("{host}:{port}") };
        Self { host: host.to_owned(), port, address }
    }

    pub async fn post(&self, request: &ServiceRequest) -> Result<Response, Failure> {
        let stream = self.connect().await?;
        let (mut sender, connection) = http1::handshake(ReadableAfterFailedWrite(stream))
            .await
            .map_err(|error| self.broken(&error))?;
        // Dropping the set stops the task, so a cancelled call closes its connection.
        let mut driver = JoinSet::new();
        driver.spawn(connection);

        let response = answered_in_time(sender.send_request(self.http_request(request)))
            .await?
            .map_err(|error| self.broken(&error))?;
        let status = response.status();
        if status == StatusCode::PAYLOAD_TOO_LARGE {
            return Err(Failure::TooLarge);
        }
        let content_type = response.headers().get(CONTENT_TYPE);
        let is_event_stream =
            content_type.is_some_and(|value| value.as_bytes().starts_with(b"text/event-stream"));
        let mut incoming = response.into_body();
        let mut body = Vec::new();
        while let Some(frame) = answered_in_time(incoming.frame()).await? {
            if let Ok(data) = frame.map_err(|error| self.broken(&error))?.into_data() {
                body.extend_from_slice(&data);
            }
        }
        Ok(Response { status: status.as_u16(), is_event_stream, body })
    }

    pub fn unexpected(&self, status: Option<u16>) -> Failure {
        Failure::Unexpected { address: self.address.clone(), status }
    }

    async fn connect(&self) -> Result<TcpStream, Failure> {
        let connecting = TcpStream::connect((self.host.as_str(), self.port));
        let outcome = match timeout(CONNECT_LIMIT, connecting).await {
            Ok(outcome) => outcome,
            Err(_) => Err(ErrorKind::TimedOut.into()),
        };
        outcome.map_err(|error| Failure::NotSent {
            address: self.address.clone(),
            reason: match error.kind() {
                ErrorKind::ConnectionRefused => "connection refused".into(),
                ErrorKind::TimedOut => "timed out".into(),
                _ => error.to_string(),
            },
        })
    }

    fn http_request(&self, request: &ServiceRequest) -> hyper::Request<Full<Bytes>> {
        let mut http = hyper::Request::post("/mcp")
            .header(HOST, &self.address)
            .header(CONTENT_TYPE, "application/json")
            .header(ACCEPT, "application/json, text/event-stream")
            .header("mcp-protocol-version", MODERN_VERSION)
            .header("mcp-method", request.method);
        if let Some(tool) = &request.tool {
            http = http.header("mcp-name", tool);
        }
        http.body(Full::new(request.body.clone())) // shares the bytes
            .expect("the address comes from the settings and the tool's name has been checked")
    }

    fn broken(&self, error: &hyper::Error) -> Failure {
        if error.is_parse() { self.unexpected(None) } else { Failure::Lost }
    }
}

async fn answered_in_time<F: Future>(step: F) -> Result<F::Output, Failure> {
    timeout(SILENCE_LIMIT, step).await.map_err(|_| Failure::Silent)
}

/// The service refuses a request that is too large without reading it to the end, and
/// closes its side. Writing then fails while the refusal is already waiting to be read,
/// so a failed write is not reported: reading tells what has happened.
struct ReadableAfterFailedWrite(TcpStream);

impl hyper::rt::Read for ReadableAfterFailedWrite {
    fn poll_read(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        mut target: ReadBufCursor<'_>,
    ) -> Poll<Result<(), Error>> {
        let mut storage = [0; READ_SIZE];
        let size = storage.len().min(target.remaining());
        let mut buffer = ReadBuf::new(&mut storage[..size]);
        ready!(Pin::new(&mut self.0).poll_read(context, &mut buffer))?;
        target.put_slice(buffer.filled());
        Poll::Ready(Ok(()))
    }
}

impl hyper::rt::Write for ReadableAfterFailedWrite {
    fn poll_write(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<Result<usize, Error>> {
        let written = ready!(Pin::new(&mut self.0).poll_write(context, bytes));
        Poll::Ready(Ok(written.unwrap_or(bytes.len())))
    }

    fn poll_flush(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Result<(), Error>> {
        Pin::new(&mut self.0).poll_flush(context)
    }

    fn poll_shutdown(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Result<(), Error>> {
        Pin::new(&mut self.0).poll_shutdown(context)
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpListener;

    use super::*;

    #[tokio::test]
    async fn a_service_that_stays_silent_is_given_up() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = ServiceClient::new("127.0.0.1", listener.local_addr().unwrap().port());
        let silent_service = async {
            let (mut stream, _) = listener.accept().await.unwrap();
            stream.read_u8().await.unwrap(); // the request is on its way
            tokio::time::pause(); // the clock now jumps ahead whenever everybody waits
            std::future::pending::<()>().await;
        };
        let request = ServiceRequest { method: "tools/list", tool: None, body: "{}".into() };
        let outcome = tokio::select! {
            outcome = client.post(&request) => outcome,
            () = silent_service => unreachable!(),
        };
        let failure = outcome.err().unwrap();
        assert_eq!(failure.to_string(), "KeepClue service did not answer within 300 s.");
    }

    #[test]
    fn an_ipv6_address_is_written_in_brackets() {
        assert_eq!(ServiceClient::new("::1", 8765).address, "[::1]:8765");
    }
}
