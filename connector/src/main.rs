//! `keepclue-mcp`: what each agent's MCP client starts to reach the shared KeepClue service.
//!
//! One copy runs for every agent, so it only relays. The service holds the store and the
//! models; `keepclue-launcher`, a short Python process, knows the settings and starts it.

mod agent_protocol;
mod held_locks;
mod launcher;
mod relay;
mod service_client;
mod service_protocol;
mod stdio;

use std::process::ExitCode;

use agent_protocol::Server;
use launcher::Launcher;
use relay::Relay;
use service_client::ServiceClient;
use service_protocol::Session;

/// The allocator of macOS keeps the pages of large answers after they are freed, and the
/// connector would grow to several times its size.
#[global_allocator]
static ALLOCATOR: dlmalloc::GlobalDlmalloc = dlmalloc::GlobalDlmalloc;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("{reason}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let program = std::env::current_exe()
        .and_then(|path| path.canonicalize())
        .map_err(|error| format!("KeepClue cannot find its own program: {error}"))?;
    // Before anything else of this version is used, so that an update cannot delete it.
    let _version_lock = held_locks::lock_version(&program)?;
    let launcher = Launcher::beside(&program);
    let profile = launcher.profile()?;
    if std::env::args().nth(1).as_deref() == Some("--version") {
        println!("{}", profile.version);
        return Ok(());
    }

    let _marker = held_locks::mark_present(&profile.connectors_dir, &profile.session_id)?;
    let relay = Relay::new(
        Server { name: profile.name, version: profile.version, instructions: profile.instructions },
        Session { key: profile.session_meta_key, id: profile.session_id },
        ServiceClient::new(&profile.host, profile.port),
        launcher,
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("KeepClue cannot start: {error}"))?;
    let output = stdio::Output::start();
    runtime.block_on(relay.serve(stdio::read_lines(), &output));
    output.finish();
    runtime.shutdown_background();
    Ok(())
}
