//! MCP as the service speaks it: version 2026-07-28, one POST per request.

use std::borrow::Cow;
use std::collections::BTreeMap;

use bytes::Bytes;
use serde::Deserialize;
use serde_json::json;
use serde_json::value::RawValue;

use crate::agent_protocol::{self, Call, Generation, MODERN_VERSION, SERVER_INFO_KEY, VERSION_KEY};

const CLIENT_CAPABILITIES_KEY: &str = "io.modelcontextprotocol/clientCapabilities";

/// Always the same: a connection carries a single request.
const REQUEST_ID: &str = "1";

/// What a result of the modern protocol has and older agents do not know.
const MODERN_MEMBERS: [&str; 3] = ["resultType", "ttlMs", "cacheScope"];

/// The connector's session, stamped by the service on what its agent stores.
pub struct Session {
    pub key: String,
    pub id: String,
}

pub struct ServiceRequest {
    pub method: &'static str,
    pub tool: Option<String>,
    pub body: Bytes,
}

/// The parameters are built anew, so an agent cannot pass anything the service would take
/// for the connector's word, such as another session id.
pub fn request(call: &agent_protocol::Request, session: &Session) -> ServiceRequest {
    let meta = json!({
        VERSION_KEY: MODERN_VERSION,
        CLIENT_CAPABILITIES_KEY: {},
        session.key.as_str(): session.id,
    });
    let (method, tool, params) = match call {
        agent_protocol::Request::ListTools { cursor: None } => {
            ("tools/list", None, format!(r#"{{"_meta":{meta}}}"#))
        }
        agent_protocol::Request::ListTools { cursor: Some(cursor) } => {
            let cursor = json!(cursor);
            ("tools/list", None, format!(r#"{{"_meta":{meta},"cursor":{cursor}}}"#))
        }
        agent_protocol::Request::CallTool { name, arguments } => {
            let quoted = json!(name);
            let params = format!(r#"{{"_meta":{meta},"name":{quoted},"arguments":{arguments}}}"#);
            ("tools/call", Some(name.clone()), params)
        }
    };
    let body =
        format!(r#"{{"jsonrpc":"2.0","id":{REQUEST_ID},"method":"{method}","params":{params}}}"#);
    ServiceRequest { method, tool, body: body.into() }
}

/// The agent's answer from the body of an HTTP response; `None` if it holds no answer.
pub fn answer(call: &Call, body: &[u8], is_event_stream: bool) -> Option<String> {
    let body = std::str::from_utf8(body).ok()?;
    let message = if is_event_stream { last_event(body)? } else { Cow::Borrowed(body) };
    if !message.trim_start().starts_with('{') {
        return None;
    }
    let message: Answer = serde_json::from_str(&message).ok()?;
    if message.id.map(RawValue::get) != Some(REQUEST_ID) {
        return None; // from a program that was not asked what we asked
    }
    match message {
        Answer { jsonrpc: Some("2.0"), result: Some(result), error: None, .. } => {
            let result = match call.generation {
                Generation::Modern => Cow::Borrowed(result.get()),
                Generation::Handshake => Cow::Owned(without_modern_members(result)?),
            };
            Some(agent_protocol::answer(&call.id, "result", &result))
        }
        Answer { jsonrpc: Some("2.0"), result: None, error: Some(error), .. } => {
            Some(agent_protocol::answer(&call.id, "error", error.get()))
        }
        _ => None,
    }
}

#[derive(Deserialize)]
struct Answer<'a> {
    jsonrpc: Option<&'a str>,
    #[serde(borrow)]
    id: Option<&'a RawValue>,
    #[serde(borrow)]
    result: Option<&'a RawValue>,
    #[serde(borrow)]
    error: Option<&'a RawValue>,
}

/// The data of the last event that has any. The answer ends the stream; what comes before
/// it are pings.
fn last_event(stream: &str) -> Option<Cow<'_, str>> {
    let mut last = None;
    let mut current: Option<Cow<str>> = None;
    for line in stream.lines() {
        if line.is_empty() {
            last = current.take().or(last);
        } else if let Some(data) = line.strip_prefix("data:") {
            let data = data.strip_prefix(' ').unwrap_or(data);
            current = Some(match current {
                None => Cow::Borrowed(data),
                Some(before) => Cow::Owned(format!("{before}\n{data}")),
            });
        }
    }
    last
}

fn without_modern_members(result: &RawValue) -> Option<String> {
    let mut members: BTreeMap<Cow<str>, Box<RawValue>> = serde_json::from_str(result.get()).ok()?;
    for name in MODERN_MEMBERS {
        members.remove(name);
    }
    if let Some(meta) = members.remove("_meta") {
        let mut meta: BTreeMap<Cow<str>, &RawValue> = serde_json::from_str(meta.get()).ok()?;
        meta.remove(SERVER_INFO_KEY);
        if !meta.is_empty() {
            members.insert("_meta".into(), serde_json::value::to_raw_value(&meta).ok()?);
        }
    }
    serde_json::to_string(&members).ok()
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;
    use crate::agent_protocol::{Id, Request};

    fn call(generation: Generation) -> Call {
        let request = Request::ListTools { cursor: None };
        Call { id: Id::Text("a".into()), generation, request }
    }

    fn read(generation: Generation, body: &str, is_event_stream: bool) -> Option<Value> {
        let text = answer(&call(generation), body.as_bytes(), is_event_stream)?;
        Some(serde_json::from_str(&text).unwrap())
    }

    #[test]
    fn older_agents_do_not_see_members_of_the_modern_protocol() {
        let body = r#"{"jsonrpc":"2.0","id":1,"result":{"tools":[{"_meta":{"ttlMs":1}}],"ttlMs":0,
            "cacheScope":"private","resultType":"complete","new":[1.0],
            "_meta":{"io.modelcontextprotocol/serverInfo":{"name":"x"}}}}"#;
        assert_eq!(
            read(Generation::Handshake, body, false).unwrap(),
            json!({"jsonrpc": "2.0", "id": "a",
                   "result": {"tools": [{"_meta": {"ttlMs": 1}}], "new": [1.0]}}),
        );
        let whole = read(Generation::Modern, body, false).unwrap();
        assert_eq!(whole["result"]["cacheScope"], "private");

        let body = body.replace(r#"{"name":"x"}"#, r#"{},"kept":1"#);
        let result = read(Generation::Handshake, &body, false).unwrap();
        assert_eq!(result["result"]["_meta"], json!({"kept": 1}));
    }

    #[test]
    fn an_event_stream_ends_with_the_answer() {
        let stream = ": ping\r\n\r\nevent: message\r\ndata: \r\n\r\nevent: message\r\n\
            data: {\"jsonrpc\":\"2.0\",\"id\":1,\r\ndata: \"error\":{\"code\":1}}\r\n\r\n";
        let error = read(Generation::Handshake, stream, true).unwrap();
        assert_eq!(error, json!({"jsonrpc": "2.0", "id": "a", "error": {"code": 1}}));
    }

    #[test]
    fn anything_else_is_not_an_answer() {
        for body in [
            "",
            "<html>",
            "[]",
            "{}",
            r#"{"id":1,"result":{}}"#,
            r#"{"jsonrpc":"2.0","id":1}"#,
            r#"{"jsonrpc":"2.0","result":{}}"#,
            r#"{"jsonrpc":"2.0","id":77,"error":{}}"#,
        ] {
            assert_eq!(read(Generation::Handshake, body, false), None, "{body}");
        }
    }
}
