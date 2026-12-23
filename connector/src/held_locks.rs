//! File locks the connector holds for as long as it lives: until the returned file is
//! dropped. The kernel frees them however the process ends, so a crash leaves nothing.

use std::fs::{File, OpenOptions, TryLockError};
use std::io::ErrorKind;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::thread::sleep;
use std::time::Duration;

const MARKER_ATTEMPTS: u32 = 50;
const MARKER_PAUSE: Duration = Duration::from_millis(10);

/// Keep an update from deleting this version: it removes only versions whose interpreter
/// nobody has locked. A source checkout has no such file, and no updates to guard against.
pub fn lock_version(program: &Path) -> Result<Option<File>, String> {
    let failed = |error| format!("KeepClue cannot lock its installed version: {error}");
    let Some(root) = program.parent().and_then(Path::parent) else {
        return Ok(None);
    };
    let interpreter = match File::open(root.join("python/bin/python3.13")) {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(failed(error)),
    };
    interpreter.lock_shared().map_err(failed)?;
    if is_deleted(&interpreter).map_err(failed)? {
        return Err("This KeepClue version was removed by an update. Reconnect the agent.".into());
    }
    Ok(Some(interpreter))
}

/// Mark this connector as alive. The service counts the marker files somebody holds locked,
/// deletes the others, and exits once none is left.
pub fn mark_present(directory: &Path, session_id: &str) -> Result<File, String> {
    let path = directory.join(format!("{session_id}.lock"));
    let failed = |error| format!("KeepClue cannot lock {}: {error}", path.display());
    for _ in 0..MARKER_ATTEMPTS {
        let marker = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(&path)
            .map_err(failed)?;
        match marker.try_lock() {
            // The service may delete the file between the open and the lock.
            Ok(()) if is_deleted(&marker).map_err(failed)? => {}
            Ok(()) => return Ok(marker),
            // The service holds the lock for the moment it looks at the file.
            Err(TryLockError::WouldBlock) => sleep(MARKER_PAUSE),
            Err(TryLockError::Error(error)) => return Err(failed(error)),
        }
    }
    Err(failed(ErrorKind::WouldBlock.into()))
}

fn is_deleted(file: &File) -> std::io::Result<bool> {
    Ok(file.metadata()?.nlink() == 0)
}
