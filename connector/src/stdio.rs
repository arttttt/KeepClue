//! The agent's side: JSON messages, one per line, on stdin and stdout.
//!
//! Each direction has a thread of its own, so an agent that is slow to read its answers
//! does not hold up the calls in flight.

use std::io::{BufRead, Write};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

use tokio::sync::mpsc as async_mpsc;

const LINES_AHEAD: usize = 16;

/// The lines of stdin. The channel closes with it.
pub fn read_lines() -> async_mpsc::Receiver<Vec<u8>> {
    let (sender, lines) = async_mpsc::channel(LINES_AHEAD);
    thread::spawn(move || {
        let mut stdin = std::io::stdin().lock();
        loop {
            let mut line = Vec::new();
            match stdin.read_until(b'\n', &mut line) {
                Ok(0) | Err(_) => return,
                Ok(_) if sender.blocking_send(line).is_err() => return,
                Ok(_) => {}
            }
        }
    });
    lines
}

/// The only writer to stdout, so messages never mix.
pub struct Output {
    messages: mpsc::Sender<String>,
    writer: JoinHandle<()>,
}

impl Output {
    pub fn start() -> Self {
        let (messages, queue) = mpsc::channel::<String>();
        let writer = thread::spawn(move || {
            let mut stdout = std::io::stdout().lock();
            for message in queue {
                let written = stdout.write_all(&one_line(message));
                if written.and_then(|()| stdout.flush()).is_err() {
                    return; // the agent has stopped reading; its stdin closes next
                }
            }
        });
        Self { messages, writer }
    }

    pub fn write(&self, message: String) {
        // Fails only when the agent has stopped reading: nobody is left to tell.
        let _ = self.messages.send(message);
    }

    /// Wait until everything is written.
    pub fn finish(self) {
        drop(self.messages);
        let _ = self.writer.join();
    }
}

/// JSON may be laid out over several lines, but here a line break ends the message: whoever
/// answers for the service could pass off the next line as a message of its own. Inside
/// JSON strings line breaks are always escaped, so these are only layout.
fn one_line(message: String) -> Vec<u8> {
    let mut line = message.into_bytes();
    for byte in &mut line {
        if matches!(byte, b'\n' | b'\r') {
            *byte = b' ';
        }
    }
    line.push(b'\n');
    line
}
