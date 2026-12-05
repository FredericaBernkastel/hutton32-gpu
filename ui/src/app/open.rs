//! Patterns and rules (ui/spec.html, Patterns and rules): opening a file off the frame, with the
//! universe on screen kept until the new one is whole; the rule changed under the same cells;
//! soups; the recent list; the drawer's library.

use std::path::Path;

use super::*;
use crate::{keys::Mods, patterns::Kind};

/// How deep the library's folders are read.
const LIBRARY_DEPTH: u32 = 5;

/// The highest state a pattern's cells use.
pub fn max_state(p: &Pattern) -> u32 {
  match p {
    Pattern::Cells(g) => g.cells.iter().copied().max().unwrap_or(0) as u32,
    Pattern::Sparse(c) => c.iter().map(|c| c.1).max().unwrap_or(0) as u32,
    Pattern::Macrocell(m) => m
      .nodes
      .iter()
      .map(|n| match n {
        ghl::io::McNode::Inner(1, s) => s.iter().copied().max().unwrap_or(0) as u32,
        ghl::io::McNode::Inner(..) => 0,
        ghl::io::McNode::Leaf8(b) => u32::from(*b != 0),
      })
      .max()
      .unwrap_or(0),
  }
}

impl App {
  pub(super) fn file_action(&mut self, a: &str) -> bool {
    match a {
      "file.reload" => match self.doc.path.clone() {
        Some(p) => {
          self.start_open(p, true);
          true
        }
        None => {
          self.refuse(Refusal::Unavailable { asked: "Not read again".into(), why: "the pattern came from no file".into(), next: "Open a pattern (Ctrl+O)".into() });
          false
        }
      },
      "file.library" => {
        self.open_panel(PanelId::Drawer);
        self.focus = Focus::Panel(PanelId::Drawer);
        self.library.typing = true;
        true
      }
      "file.open" | "file.recent" | "file.rule" | "file.soup" => {
        if let Some(ask) = Self::asks(a) {
          self.ask(a, ask);
        }
        true
      }
      _ => false,
    }
  }

  /// A path named, dropped or picked: a pattern opens, a rule file changes the rule.
  pub(super) fn open_path(&mut self, path: PathBuf) {
    self.chrome_dirty = true;
    match patterns::kind(&path).0 {
      Kind::Rule => {
        self.change_rule(&path.display().to_string());
      }
      Kind::Other => self.refuse(Refusal::NotAPattern { file: patterns::file_name(&path) }),
      _ => self.start_open(path, false),
    }
  }

  /// Read a pattern on a thread of its own; the message row says how far it is.
  fn start_open(&mut self, path: PathBuf, keep_view: bool) {
    if let Some(o) = self.opening.take() {
      o.job.progress.stop();
    }
    let dirs = self.settings.rule_folders.clone();
    let p = path.clone();
    let job = Job::spawn("opening", move |progress| patterns::open(&p, &dirs, progress));
    self.message = Some(Message::Work { what: format!("Reading {}", patterns::file_name(&path)), done: 0, total: 0 });
    self.opening = Some(Opening { job, keep_view });
  }

  /// The open finished: the new universe, or the refusal with the old one still there.
  pub(super) fn poll_open(&mut self) {
    let Some(o) = &mut self.opening else { return };
    let (done, total) = o.job.progress.get();
    let Some(result) = o.job.poll() else {
      if let Some(Message::Work { done: d, total: t, .. }) = &mut self.message {
        if (*d, *t) != (done, total) {
          *d = done;
          *t = total;
          self.chrome_dirty = true;
        }
      }
      return;
    };
    let keep_view = o.keep_view;
    self.opening = None;
    self.chrome_dirty = true;
    match result.and_then(|o| universe(&o, &self.engines).map(|u| (o, u))) {
      Ok((opened, u)) => {
        let bb = u.bounding_box();
        let doc = Doc {
          path: Some(opened.path.clone()),
          name: patterns::file_name(&opened.path),
          rule: opened.rule.clone(),
          size: bb.map_or((0, 0), |b| (b.w, b.h)),
          tick: self.tick_of(&opened.path),
          soup: None,
        };
        self.settings.opened(opened.path.clone(), opened.rule.name().to_string());
        self.settings.last_folder = opened.path.parent().map(Path::to_path_buf);
        self.replace(u, doc);
        self.message = None;
        self.bbox = Some((bb, self.now));
        if !keep_view {
          self.cursor = None;
          self.fit_now(bb);
        }
        self.send_view();
      }
      Err(r) => self.refuse(r),
    }
  }

  /// The same cells under another rule; states the rule does not have are refused first.
  pub(super) fn change_rule(&mut self, text: &str) -> bool {
    let t = text.trim();
    let as_path = crate::files::expand(t);
    let rule = if matches!(patterns::kind(&as_path).0, Kind::Rule) {
      patterns::rule_file(&as_path)
    } else {
      patterns::find_rule(t, self.doc.path.as_deref().and_then(Path::parent), &self.settings.rule_folders)
    };
    let rule = match rule {
      Ok(r) => r,
      Err(r) => {
        self.refuse(r);
        return false;
      }
    };
    let saved = self.session.with(|u| {
      let mut out = Vec::new();
      u.save(ghl::Format::Macrocell, &mut out).map(|_| out)
    });
    let pattern =
      match saved.map_err(|e| e.to_string()).and_then(|b| String::from_utf8(b).map_err(|e| e.to_string())).and_then(|t| ghl::Macrocell::parse(&t).map_err(|e| e.to_string())) {
        Ok(m) => Pattern::Macrocell(m),
        Err(why) => {
          self.refuse(Refusal::Unavailable { asked: format!("Rule not changed to {}", rule.name()), why, next: "The universe is unchanged".into() });
          return false;
        }
      };
    let needs = max_state(&pattern) + 1;
    if needs > rule.states() {
      self.refuse(Refusal::States { rule: rule.name().to_string(), has: rule.states(), needs });
      return false;
    }
    let opened = Opened { path: self.doc.path.clone().unwrap_or_else(|| PathBuf::from(&self.doc.name)), pattern, rule: rule.clone() };
    match universe(&opened, &self.engines) {
      Ok(u) => {
        let doc = Doc { rule, ..self.doc.clone() };
        self.replace(u, doc);
        self.send_view();
        true
      }
      Err(r) => {
        self.refuse(r);
        false
      }
    }
  }

  /// A random soup: the side asked, the rule asked (else this one), the seed asked (else the
  /// next of the app's own), the seed shown.
  pub(super) fn make_soup(&mut self, side: u32, rule: Option<&str>, seed: Option<u64>) -> bool {
    let rule = match rule {
      Some(r) => match patterns::find_rule(r, None, &self.settings.rule_folders) {
        Ok(r) => r,
        Err(r) => {
          self.refuse(r);
          return false;
        }
      },
      None => self.doc.rule.clone(),
    };
    let seed = seed.unwrap_or_else(|| {
      self.seed = self.seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
      self.seed >> 16
    });
    let grid = patterns::soup(side, rule.states(), seed);
    let name = format!("soup {side}×{side}, seed {seed}");
    let opened = Opened { path: PathBuf::from(&name), pattern: Pattern::Cells(grid), rule: rule.clone() };
    match universe(&opened, &self.engines) {
      Ok(u) => {
        let bb = u.bounding_box();
        let doc = Doc { path: None, name, rule, size: bb.map_or((0, 0), |b| (b.w, b.h)), tick: None, soup: Some((side, seed)) };
        self.replace(u, doc);
        self.bbox = Some((bb, self.now));
        self.cursor = None;
        self.fit_now(bb);
        true
      }
      Err(r) => {
        self.refuse(r);
        false
      }
    }
  }

  pub(super) fn open_recent(&mut self, idx: usize) {
    let Some(r) = self.settings.recent.get(idx).cloned() else { return };
    if !crate::files::exists(&r.path) {
      self.refuse(Refusal::Gone { file: patterns::file_name(&r.path) });
      return;
    }
    self.open_path(r.path);
  }

  // ---- the library ------------------------------------------------------------------------

  /// Read the library's folders, and then their files' headers, off the frame.
  pub(super) fn scan_library(&mut self) {
    let folders = self.settings.drawer.folders.clone();
    self.scanning = Some(Job::spawn("the library", move |_| folders.iter().map(|d| patterns::folder(d, LIBRARY_DEPTH)).collect()));
  }

  pub(super) fn poll_library(&mut self) {
    if let Some(j) = &mut self.scanning {
      if let Some(roots) = j.poll() {
        self.scanning = None;
        let mut paths = Vec::new();
        fn walk(f: &Folder, out: &mut Vec<PathBuf>) {
          out.extend(f.files.iter().map(|e| e.path.clone()));
          for s in &f.folders {
            walk(s, out);
          }
        }
        for r in &roots {
          walk(r, &mut paths);
        }
        self.library.roots = roots;
        self.heading = Some(Job::spawn("the library's headers", move |progress| {
          let n = paths.len() as u64;
          paths
            .into_iter()
            .enumerate()
            .take_while(|_| !progress.stopped())
            .map(|(i, p)| {
              progress.set(i as u64, n);
              let h = patterns::header(&p);
              (p, h)
            })
            .collect()
        }));
        self.chrome_dirty = true;
      }
    }
    if let Some(j) = &mut self.heading {
      if let Some(h) = j.poll() {
        self.heading = None;
        self.library.headers.extend(h);
        self.chrome_dirty = true;
      }
    }
  }

  /// Whether the library's folders have been read.
  pub fn library_ready(&self) -> bool {
    self.scanning.is_none()
  }

  /// Whether the files' headers have been read.
  pub fn headers_ready(&self) -> bool {
    self.heading.is_none() && self.scanning.is_none()
  }

  /// The drawer's rows: at its smallest step the open pattern's folder, a row a file; larger,
  /// every folder as a tree, the open ones open. Typing narrows them to the names that hold it.
  pub fn drawer_rows(&self, step: usize) -> Vec<DrawerRow> {
    let filter = self.library.filter.to_lowercase();
    let open_dir = self.doc.path.as_ref().and_then(|p| p.parent()).map(Path::to_path_buf);
    let mut rows = Vec::new();
    fn find<'a>(f: &'a Folder, dir: &Path) -> Option<&'a Folder> {
      if f.path == dir {
        return Some(f);
      }
      f.folders.iter().find_map(|s| find(s, dir))
    }
    if step == 0 && filter.is_empty() {
      if let Some(f) = open_dir.as_ref().and_then(|d| self.library.roots.iter().find_map(|r| find(r, d))) {
        rows.push(DrawerRow { depth: 0, name: f.name.clone(), path: f.path.clone(), folder: true, open: true, count: f.files.len(), size: 0, modified: 0 });
        rows.extend(self.files_sorted(f).into_iter().map(|e| DrawerRow {
          depth: 1,
          name: e.name.clone(),
          path: e.path.clone(),
          folder: false,
          open: false,
          count: 0,
          size: e.size,
          modified: e.modified,
        }));
        return rows;
      }
    }
    fn holds(f: &Folder, q: &str) -> bool {
      f.files.iter().any(|e| e.name.to_lowercase().contains(q)) || f.folders.iter().any(|s| holds(s, q))
    }
    fn walk(app: &App, f: &Folder, depth: usize, q: &str, rows: &mut Vec<DrawerRow>) {
      if !q.is_empty() && !holds(f, q) {
        return;
      }
      let open = !q.is_empty() || app.settings.open_folders.contains(&f.path);
      rows.push(DrawerRow { depth, name: f.name.clone(), path: f.path.clone(), folder: true, open, count: f.count(), size: 0, modified: 0 });
      if !open {
        return;
      }
      for s in &f.folders {
        walk(app, s, depth + 1, q, rows);
      }
      for e in app.files_sorted(f) {
        if q.is_empty() || e.name.to_lowercase().contains(q) {
          rows.push(DrawerRow { depth: depth + 1, name: e.name.clone(), path: e.path.clone(), folder: false, open: false, count: 0, size: e.size, modified: e.modified });
        }
      }
    }
    for r in &self.library.roots {
      walk(self, r, 0, &filter, &mut rows);
    }
    rows
  }

  fn files_sorted<'a>(&self, f: &'a Folder) -> Vec<&'a crate::files::Entry> {
    let mut v: Vec<&crate::files::Entry> = f.files.iter().collect();
    match self.library.sort {
      1 => v.sort_by_key(|e| self.library.headers.get(&e.path).and_then(|h| h.rule.clone()).unwrap_or_default()),
      2 => v.sort_by_key(|e| std::cmp::Reverse(e.size)),
      3 => v.sort_by_key(|e| std::cmp::Reverse(e.modified)),
      _ => {}
    }
    v
  }

  /// The step the drawer is drawn at now.
  pub fn drawer_step(&self) -> usize {
    self.layout.panel(PanelId::Drawer).map_or(0, |b| b.step)
  }

  pub(super) fn drawer_cmd(&mut self, d: DrawerCmd) {
    self.chrome_dirty = true;
    match d {
      DrawerCmd::Row(i) => {
        self.library.selected = i;
        self.drawer_enter();
      }
      DrawerCmd::Sort(c) => self.library.sort = c,
      DrawerCmd::Field => {
        self.focus = Focus::Panel(PanelId::Drawer);
        self.library.typing = true;
      }
    }
  }

  /// Enter on the drawer's chosen row: a folder opens or closes, a pattern opens.
  fn drawer_enter(&mut self) {
    let rows = self.drawer_rows(self.drawer_step());
    let Some(r) = rows.get(self.library.selected).cloned() else { return };
    if r.folder {
      if r.open {
        self.settings.open_folders.retain(|p| *p != r.path);
      } else {
        self.settings.open_folders.push(r.path);
      }
    } else {
      self.library.typing = false;
      self.open_path(r.path);
    }
  }

  /// A key in the drawer's field.
  pub(super) fn drawer_key(&mut self, p: Press) -> bool {
    if p.mods.ctrl || p.mods.alt || matches!(p.key, Key::F(_)) {
      return false;
    }
    match p.key {
      Key::Backspace => {
        self.library.filter.pop();
        self.library.selected = 0;
      }
      Key::Up | Key::Down | Key::Enter => return self.drawer_nav(p),
      _ => {}
    }
    self.chrome_dirty = true;
    true
  }

  /// A key over the drawer's list: the arrows move through it, Enter acts.
  pub(super) fn drawer_nav(&mut self, p: Press) -> bool {
    if p.mods != Mods::NONE {
      return false;
    }
    let n = self.drawer_rows(self.drawer_step()).len();
    match p.key {
      Key::Up => self.library.selected = self.library.selected.saturating_sub(1),
      Key::Down => self.library.selected = (self.library.selected + 1).min(n.saturating_sub(1)),
      Key::Enter => self.drawer_enter(),
      Key::Right | Key::Left => {
        let rows = self.drawer_rows(self.drawer_step());
        let Some(r) = rows.get(self.library.selected).cloned() else { return true };
        if r.folder && (p.key == Key::Right) != r.open {
          self.drawer_enter();
        }
      }
      _ => return false,
    }
    self.chrome_dirty = true;
    true
  }
}
