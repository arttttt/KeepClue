//! MCP as the agent speaks it: what to do with a line, and how answers to it look.
//!
//! Agents use one of two generations of the protocol. Older ones start with a handshake;
//! since 2026-07-28 there is none, and every request names its version in `_meta`. So each
//! message says by itself which rules apply, and nothing is remembered between messages.

use std::borrow::Cow;
use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Value, json};

pub const MODERN_VERSION: &str = "2026-07-28";
pub const VERSION_KEY: &str = "io.modelcontextprotocol/protocolVersion";
pub const SERVER_INFO_KEY: &str = "io.modelcontextprotocol/serverInfo";

const LATEST_HANDSHAKE: &str = "2025-11-25";
const HANDSHAKES: [&str; 4] = ["2024-11-05", "2025-03-26", "2025-06-18", LATEST_HANDSHAKE];

const CONNECTION_CLOSED: i32 = -32000;
const UNSUPPORTED_VERSION: i32 = -32022;
const METHOD_NOT_FOUND: i32 = -32601;
const INVALID_PARAMS: i32 = -32602;
const INTERNAL_ERROR: i32 = -32603;

/// How the service introduces itself.
pub struct Server {
    pub name: String,
    pub version: String,
    pub instructions: String,
}

#[derive(Debug)]
pub enum Action {
    Answer(String),
    Forward(Call),
    Cancel(Id),
    Ignore,
}

/// A request only the service can answer.
#[derive(Debug)]
pub struct Call {
    pub id: Id,
    pub generation: Generation,
    pub request: Request,
}

#[derive(Debug)]
pub enum Request {
    ListTools { cursor: Option<String> },
    CallTool { name: String, arguments: Box<RawValue> },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Generation {
    Handshake,
    Modern,
}

/// A request id: a string or an integer, returned exactly as it came.
#[derive(Clone, Debug, PartialEq)]
pub enum Id {
    Text(String),
    Integer(String),
}

impl Id {
    fn parse(raw: &RawValue) -> Option<Self> {
        let text = raw.get();
        if text.starts_with('"') {
            return serde_json::from_str(text).ok().map(Self::Text);
        }
        let digits = text.strip_prefix('-').unwrap_or(text);
        let integer = !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit());
        integer.then(|| Self::Integer(text.to_owned()))
    }
}

#[derive(Deserialize)]
struct Message<'a> {
    #[serde(borrow)]
    jsonrpc: Option<Cow<'a, str>>,
    #[serde(borrow)]
    id: Option<&'a RawValue>,
    #[serde(borrow)]
    method: Option<Cow<'a, str>>,
    #[serde(borrow)]
    params: Option<&'a RawValue>,
}

type Object<'a> = BTreeMap<Cow<'a, str>, &'a RawValue>;

/// Decide what to do with one line from the agent.
pub fn read(line: &[u8], server: &Server) -> Action {
    // One broken character must not leave the agent waiting for an answer.
    let line = String::from_utf8_lossy(line);
    // A line that is not a well-formed message gets no answer: there is no id to answer to.
    let Some(message) = parse_message(&line) else {
        return Action::Ignore;
    };
    let Some(method) = message.method else {
        return Action::Ignore; // an answer, though nothing was asked
    };
    let params = match message.params.map(parse_object) {
        None => Object::new(),
        Some(Some(params)) => params,
        Some(None) => return Action::Ignore,
    };
    let Some(id) = message.id else {
        return notification(&method, &params);
    };
    let Some(id) = Id::parse(id) else {
        return Action::Ignore;
    };
    // Asks for a handshake by itself, even if an agent that knows both ways adds a version.
    if method == "initialize" {
        return local(&id, initialize(&params, server));
    }
    let generation = match generation(&params) {
        Ok(generation) => generation,
        Err(refusal) => return Action::Answer(error(&id, refusal)),
    };
    match (method.as_ref(), generation) {
        ("tools/list", _) => forward(id, generation, list_tools(&params)),
        ("tools/call", _) => forward(id, generation, call_tool(&params)),
        ("ping", Generation::Handshake) => local(&id, Ok(json!({}))),
        ("server/discover", Generation::Modern) => local(&id, Ok(discover(server))),
        _ => local(&id, Err(Refusal::unknown_method(&method))),
    }
}

/// The answer to a call the service has not answered, saying why.
pub fn failure(call: &Call, reason: &str) -> String {
    match call.request {
        // As a tool's result: that is what clients show to the model.
        Request::CallTool { .. } => result(&call.id, &failed_tool(call.generation, reason)),
        Request::ListTools { .. } => error(&call.id, Refusal::new(INTERNAL_ERROR, reason, None)),
    }
}

/// The answer to a call that was still running when the agent closed stdin.
pub fn cut_off(id: &Id) -> String {
    error(id, Refusal::new(CONNECTION_CLOSED, "Connection closed", None))
}

/// An answer around a `result` or `error` that is JSON already.
pub fn answer(id: &Id, member: &str, value: &str) -> String {
    let id = match id {
        Id::Text(text) => Value::from(text.as_str()).to_string(),
        Id::Integer(digits) => digits.clone(),
    };
    format!(r#"{{"jsonrpc":"2.0","id":{id},"{member}":{value}}}"#)
}

fn parse_message(line: &str) -> Option<Message<'_>> {
    // A sequence would also fill the struct, member by member.
    if !line.trim_start().starts_with('{') {
        return None;
    }
    let message: Message = serde_json::from_str(line).ok()?;
    (message.jsonrpc.as_deref() == Some("2.0")).then_some(message)
}

fn parse_object(raw: &RawValue) -> Option<Object<'_>> {
    serde_json::from_str(raw.get()).ok()
}

fn parse_text(raw: &RawValue) -> Option<String> {
    serde_json::from_str(raw.get()).ok()
}

/// A member of the parameters; JSON `null` counts as absent.
fn member<'a>(params: &Object<'a>, name: &str) -> Option<&'a RawValue> {
    params.get(name).copied().filter(|raw| raw.get() != "null")
}

fn notification(method: &str, params: &Object) -> Action {
    if method != "notifications/cancelled" {
        return Action::Ignore;
    }
    match member(params, "requestId").and_then(Id::parse) {
        Some(id) => Action::Cancel(id),
        None => Action::Ignore,
    }
}

fn generation(params: &Object) -> Result<Generation, Refusal> {
    let Some(meta) = member(params, "_meta") else {
        return Ok(Generation::Handshake);
    };
    let meta = parse_object(meta).ok_or_else(Refusal::invalid_params)?;
    let Some(version) = meta.get(VERSION_KEY) else {
        return Ok(Generation::Handshake);
    };
    let version = parse_text(version).ok_or_else(Refusal::invalid_params)?;
    if version == MODERN_VERSION {
        return Ok(Generation::Modern);
    }
    Err(Refusal::new(
        UNSUPPORTED_VERSION,
        "Unsupported protocol version",
        Some(json!({"supported": [MODERN_VERSION], "requested": version})),
    ))
}

fn initialize(params: &Object, server: &Server) -> Result<Value, Refusal> {
    let text = |params: &Object, name| member(params, name).and_then(parse_text);
    let object = |name| member(params, name).and_then(parse_object);
    let client = object("clientInfo").ok_or_else(Refusal::invalid_params)?;
    let asked = text(params, "protocolVersion").ok_or_else(Refusal::invalid_params)?;
    if object("capabilities").is_none()
        || text(&client, "name").is_none()
        || text(&client, "version").is_none()
    {
        return Err(Refusal::invalid_params());
    }
    let agreed = HANDSHAKES.into_iter().find(|version| *version == asked);
    Ok(json!({
        "protocolVersion": agreed.unwrap_or(LATEST_HANDSHAKE),
        "capabilities": capabilities(),
        "serverInfo": server_info(server),
        "instructions": server.instructions,
    }))
}

fn discover(server: &Server) -> Value {
    json!({
        "resultType": "complete",
        "supportedVersions": [MODERN_VERSION],
        "capabilities": capabilities(),
        "instructions": server.instructions,
        "ttlMs": 0,
        "cacheScope": "private",
        "_meta": {SERVER_INFO_KEY: server_info(server)},
    })
}

fn capabilities() -> Value {
    json!({"tools": {"listChanged": false}})
}

fn server_info(server: &Server) -> Value {
    json!({"name": server.name, "version": server.version})
}

fn list_tools(params: &Object) -> Result<Request, Refusal> {
    let cursor = match member(params, "cursor") {
        None => None,
        Some(raw) => Some(parse_text(raw).ok_or_else(Refusal::invalid_params)?),
    };
    Ok(Request::ListTools { cursor })
}

fn call_tool(params: &Object) -> Result<Request, Refusal> {
    let name = member(params, "name").and_then(parse_text);
    let arguments = match member(params, "arguments") {
        None => RawValue::from_string("{}".to_owned()).ok(),
        Some(raw) => raw.get().starts_with('{').then(|| raw.to_owned()),
    };
    match (name, arguments) {
        (Some(name), Some(arguments)) => Ok(Request::CallTool { name, arguments }),
        _ => Err(Refusal::invalid_params()),
    }
}

fn forward(id: Id, generation: Generation, request: Result<Request, Refusal>) -> Action {
    match request {
        Err(refusal) => Action::Answer(error(&id, refusal)),
        Ok(Request::CallTool { name, .. }) if !fits_a_header(&name) => {
            let unknown = failed_tool(generation, &format!("Unknown tool: {name}"));
            Action::Answer(result(&id, &unknown))
        }
        Ok(request) => Action::Forward(Call { id, generation, request }),
    }
}

/// The tool's name also travels as an HTTP header. No tool is named with anything else.
fn fits_a_header(name: &str) -> bool {
    !name.is_empty()
        && name.trim_matches(' ') == name
        && name.bytes().all(|byte| (b' '..=b'~').contains(&byte))
}

fn failed_tool(generation: Generation, reason: &str) -> Value {
    let mut failed = json!({"content": [{"type": "text", "text": reason}], "isError": true});
    if generation == Generation::Modern {
        failed["resultType"] = "complete".into();
    }
    failed
}

fn local(id: &Id, outcome: Result<Value, Refusal>) -> Action {
    Action::Answer(match outcome {
        Ok(value) => result(id, &value),
        Err(refusal) => error(id, refusal),
    })
}

fn result(id: &Id, value: &Value) -> String {
    answer(id, "result", &value.to_string())
}

fn error(id: &Id, refusal: Refusal) -> String {
    let mut error = json!({"code": refusal.code, "message": refusal.message});
    if let Some(data) = refusal.data {
        error["data"] = data;
    }
    answer(id, "error", &error.to_string())
}

struct Refusal {
    code: i32,
    message: String,
    data: Option<Value>,
}

impl Refusal {
    fn new(code: i32, message: &str, data: Option<Value>) -> Self {
        Self { code, message: message.to_owned(), data }
    }

    fn invalid_params() -> Self {
        Self::new(INVALID_PARAMS, "Invalid request parameters", Some("".into()))
    }

    fn unknown_method(method: &str) -> Self {
        Self::new(METHOD_NOT_FOUND, "Method not found", Some(method.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn act(line: &str) -> Action {
        let server = Server {
            name: "keepclue".into(),
            version: "1".into(),
            instructions: "Remember.".into(),
        };
        read(line.as_bytes(), &server)
    }

    fn answered(line: &str) -> Value {
        match act(line) {
            Action::Answer(text) => serde_json::from_str(&text).unwrap(),
            other => panic!("{line} led to {other:?}"),
        }
    }

    #[test]
    fn a_tool_name_that_no_header_can_carry_is_unknown() {
        for name in ["поиск", "a\\r\\nX-Evil: 1", " search", "search ", ""] {
            let line = format!(
                r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"{name}"}}}}"#
            );
            let result = &answered(&line)["result"];
            assert_eq!(result["isError"], true, "{name}");
            let text = result["content"][0]["text"].as_str().unwrap();
            assert!(text.starts_with("Unknown tool: "), "{text}");
        }
    }

    #[test]
    fn arguments_are_forwarded_byte_for_byte() {
        let arguments = r#"{"n": 1.0, "big": 123456789012345678901234567890, "s": "\u00e9"}"#;
        let line = format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"x","arguments":{arguments}}}}}"#
        );
        let Action::Forward(Call { request: Request::CallTool { arguments: sent, .. }, .. }) =
            act(&line)
        else {
            panic!("not forwarded");
        };
        assert_eq!(sent.get(), arguments);
    }

    #[test]
    fn a_cancellation_finds_its_request_by_value_and_type() {
        let cancel = |id| {
            act(&format!(
                r#"{{"jsonrpc":"2.0","method":"notifications/cancelled","params":{{"requestId":{id}}}}}"#
            ))
        };
        assert!(matches!(cancel("7"), Action::Cancel(Id::Integer(id)) if id == "7"));
        assert!(matches!(cancel(r#""\u0037""#), Action::Cancel(Id::Text(id)) if id == "7"));
        assert!(matches!(cancel("null"), Action::Ignore));
    }

    #[test]
    fn a_failure_is_a_tool_result_for_calls_and_an_error_for_the_list() {
        let call =
            |request| Call { id: Id::Integer("1".into()), generation: Generation::Modern, request };
        let arguments = RawValue::from_string("{}".into()).unwrap();
        let tool: Value = serde_json::from_str(&failure(
            &call(Request::CallTool { name: "x".into(), arguments }),
            "why",
        ))
        .unwrap();
        assert_eq!(tool["result"]["content"][0]["text"], "why");
        assert_eq!(tool["result"]["resultType"], "complete");
        let list: Value =
            serde_json::from_str(&failure(&call(Request::ListTools { cursor: None }), "why"))
                .unwrap();
        assert_eq!(list["error"], json!({"code": -32603, "message": "why"}));
    }
}
