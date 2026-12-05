//! Work that takes longer than a frame (ui/spec.html, Work in flight): a thread of its own, how
//! far it is, and a way to stop it. The only module besides the platform that starts a thread.

use std::sync::{
  atomic::{AtomicBool, AtomicU64, Ordering},
  mpsc, Arc,
};

/// What a job sees of itself: how far it is, and whether it was asked to stop.
#[derive(Clone, Default)]
pub struct Progress {
  done: Arc<AtomicU64>,
  total: Arc<AtomicU64>,
  stop: Arc<AtomicBool>,
}

impl Progress {
  pub fn set(&self, done: u64, total: u64) {
    self.done.store(done, Ordering::Relaxed);
    self.total.store(total, Ordering::Relaxed);
  }
  pub fn get(&self) -> (u64, u64) {
    (self.done.load(Ordering::Relaxed), self.total.load(Ordering::Relaxed))
  }
  pub fn stopped(&self) -> bool {
    self.stop.load(Ordering::Relaxed)
  }
  pub fn stop(&self) {
    self.stop.store(true, Ordering::Relaxed);
  }
}

/// A job on a thread of its own, and its result once it has one.
pub struct Job<T> {
  rx: mpsc::Receiver<T>,
  pub progress: Progress,
  pub what: String,
  result: Option<T>,
}

impl<T: Send + 'static> Job<T> {
  pub fn spawn(what: impl Into<String>, f: impl FnOnce(&Progress) -> T + Send + 'static) -> Job<T> {
    let (tx, rx) = mpsc::channel();
    let progress = Progress::default();
    let p = progress.clone();
    let what = what.into();
    std::thread::Builder::new()
      .name(format!("ghl-ui {what}"))
      .spawn(move || {
        let _ = tx.send(f(&p));
      })
      .expect("a thread for work in flight");
    Job { rx, progress, what, result: None }
  }

  /// The result, once there is one (taken: a second call gives `None`).
  pub fn poll(&mut self) -> Option<T> {
    if self.result.is_none() {
      self.result = self.rx.try_recv().ok();
    }
    self.result.take()
  }

  /// Wait for the result.
  pub fn wait(mut self) -> Option<T> {
    self.result.take().or_else(|| self.rx.recv().ok())
  }
}
