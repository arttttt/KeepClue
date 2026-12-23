//! Runs `keepclue-launcher`, the Python helper that lies next to this program.
//!
//! The helper keeps the connector's working directory: relative paths in the settings are
//! relative to it. It runs in its own process group and is never killed, not even when the
//! call that needed it is cancelled: it holds the lock under which the service starts.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use serde::Deserialize;

const MAX_REASON: usize = 300; // characters; an agent reads this line

#[derive(Deserialize)]
pub struct Profile {
    pub host: String,
    pub port: u16,
    pub connectors_dir: PathBuf,
    pub session_id: String,
    pub session_meta_key: String,
    pub name: String,
    pub version: String,
    pub instructions: String,
}

pub struct Launcher {
    program: PathBuf,
}

impl Launcher {
    pub fn beside(program: &Path) -> Self {
        Self { program: program.with_file_name("keepclue-launcher") }
    }

    /// Where the service is and how to introduce it. The helper itself reports to stderr
    /// what is wrong with the settings.
    pub fn profile(&self) -> Result<Profile, String> {
        use std::os::unix::process::CommandExt;

        let output = std::process::Command::new(&self.program)
            .arg("profile")
            .process_group(0)
            .stdin(Stdio::null())
            .stderr(Stdio::inherit())
            .output()
            .map_err(|error| self.cannot_run(&error))?;
        if !output.status.success() {
            return Err(format!("keepclue-launcher: {}", output.status));
        }
        serde_json::from_slice(&output.stdout)
            .map_err(|error| format!("keepclue-launcher printed an unexpected profile: {error}"))
    }

    /// Return once the service is listening, or with the reason why it is not.
    pub async fn start(&self) -> Result<(), String> {
        let output = tokio::process::Command::new(&self.program)
            .arg("start")
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| self.cannot_run(&error))?
            .wait_with_output()
            .await
            .map_err(|error| self.cannot_run(&error))?;
        if output.status.success() {
            return Ok(());
        }
        // The reason is the last line; warnings may come before it.
        let printed = String::from_utf8_lossy(&output.stderr);
        Err(match printed.lines().rfind(|line| !line.trim().is_empty()) {
            Some(reason) => reason.chars().take(MAX_REASON).collect(),
            None => format!("KeepClue service failed to start: {}", output.status),
        })
    }

    fn cannot_run(&self, error: &std::io::Error) -> String {
        format!("KeepClue cannot run {}: {error}", self.program.display())
    }
}
