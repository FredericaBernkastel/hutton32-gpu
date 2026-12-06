//! The disk: the only module that names it (ui/spec.html, The machine under it). Bytes in and
//! out, folders listed, paths completed; what the bytes mean is the caller's.

use std::path::{Path, PathBuf};

/// A file or folder of a listing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
  pub path: PathBuf,
  pub name: String,
  pub dir: bool,
  pub size: u64,
  /// seconds since 1970, 0 where the disk does not say
  pub modified: u64,
}

pub fn read(path: &Path) -> Result<Vec<u8>, String> {
  std::fs::read(path).map_err(|e| why(&e))
}

/// Read `path` in parts, telling `progress` the bytes read so far and stopping where `stop`
/// says so.
pub fn read_with(path: &Path, progress: &dyn Fn(u64, u64), stop: &dyn Fn() -> bool) -> Result<Vec<u8>, String> {
  use std::io::Read;
  let mut f = std::fs::File::open(path).map_err(|e| why(&e))?;
  let total = f.metadata().map(|m| m.len()).unwrap_or(0);
  let mut out = Vec::with_capacity(total as usize);
  let mut buf = vec![0u8; 1 << 20];
  loop {
    if stop() {
      return Err("stopped".into());
    }
    let n = f.read(&mut buf).map_err(|e| why(&e))?;
    if n == 0 {
      break;
    }
    out.extend_from_slice(&buf[..n]);
    progress(out.len() as u64, total);
  }
  Ok(out)
}

pub fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
  if let Some(d) = path.parent() {
    std::fs::create_dir_all(d).map_err(|e| why(&e))?;
  }
  // written beside, then moved over: a crash leaves the old file whole
  let tmp = path.with_extension("tmp");
  std::fs::write(&tmp, bytes).map_err(|e| why(&e))?;
  std::fs::rename(&tmp, path).map_err(|e| why(&e))
}

/// Add `bytes` at the end of a log, making it and its folder where they are not.
pub fn append(path: &Path, bytes: &[u8]) -> Result<(), String> {
  use std::io::Write;
  if let Some(d) = path.parent() {
    std::fs::create_dir_all(d).map_err(|e| why(&e))?;
  }
  std::fs::OpenOptions::new().create(true).append(true).open(path).and_then(|mut f| f.write_all(bytes)).map_err(|e| why(&e))
}

pub fn exists(path: &Path) -> bool {
  path.exists()
}

pub fn is_dir(path: &Path) -> bool {
  path.is_dir()
}

fn entry(e: &std::fs::DirEntry) -> Option<Entry> {
  let md = e.metadata().ok()?;
  let modified = md.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
  Some(Entry { path: e.path(), name: e.file_name().to_string_lossy().into_owned(), dir: md.is_dir(), size: md.len(), modified })
}

/// The entries of a folder, folders first, then by name.
pub fn list(dir: &Path) -> Vec<Entry> {
  let mut v: Vec<Entry> = std::fs::read_dir(dir).map(|rd| rd.filter_map(|e| e.ok()).filter_map(|e| entry(&e)).collect()).unwrap_or_default();
  v.sort_by(|a, b| b.dir.cmp(&a.dir).then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase())));
  v
}

/// One entry's facts.
pub fn stat(path: &Path) -> Option<Entry> {
  let md = std::fs::metadata(path).ok()?;
  let modified = md.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
  Some(Entry { path: path.to_path_buf(), name: path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), dir: md.is_dir(), size: md.len(), modified })
}

/// A path as typed: `~` for the profile, either slash.
pub fn expand(typed: &str) -> PathBuf {
  let t = typed.trim().trim_matches('"');
  let t = t.replace('/', "\\");
  if let Some(rest) = t.strip_prefix('~') {
    if let Some(home) = std::env::var_os("USERPROFILE") {
      return PathBuf::from(home).join(rest.trim_start_matches('\\'));
    }
  }
  PathBuf::from(t)
}

/// The completions of a path being typed: the entries of its folder whose names begin with
/// what follows the last slash, folders with a slash after them.
pub fn complete(typed: &str) -> Vec<String> {
  let t = typed.replace('/', "\\");
  let (dir, stem) = match t.rfind('\\') {
    Some(i) => (&t[..=i], &t[i + 1..]),
    None => ("", t.as_str()),
  };
  let base = if dir.is_empty() { PathBuf::from(".") } else { expand(dir) };
  let stem_l = stem.to_lowercase();
  list(&base).into_iter().filter(|e| e.name.to_lowercase().starts_with(&stem_l)).map(|e| format!("{dir}{}{}", e.name, if e.dir { "\\" } else { "" })).collect()
}

/// Where the program keeps a person's settings: `%APPDATA%\GHL\settings.json`.
pub fn settings_path() -> PathBuf {
  std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(std::env::temp_dir).join("GHL").join("settings.json")
}

/// The repository the program was built in: its patterns and rules are the library's first
/// folders.
pub fn repo() -> PathBuf {
  let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
  let p = p.canonicalize().unwrap_or(p);
  // Windows' verbatim prefix, which a person never types, off
  match p.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
    Some(s) => PathBuf::from(s),
    None => p,
  }
}

/// Where what is on screen is saved: `Pictures\GHL`.
pub fn shots_folder() -> PathBuf {
  std::env::var_os("USERPROFILE").map(PathBuf::from).unwrap_or_else(std::env::temp_dir).join("Pictures").join("GHL")
}

/// A picture of `w × h` pixels in standard range, eight bits of sRGB a channel, as a PNG.
pub fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<(), String> {
  if let Some(dir) = path.parent() {
    std::fs::create_dir_all(dir).map_err(|e| why(&e))?;
  }
  let f = std::fs::File::create(path).map_err(|e| why(&e))?;
  let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w, h);
  enc.set_color(png::ColorType::Rgba);
  enc.set_depth(png::BitDepth::Eight);
  enc.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
  let mut wr = enc.write_header().map_err(|e| e.to_string())?;
  wr.write_image_data(rgba).map_err(|e| e.to_string())
}

/// A picture of `w × h` pixels in the display's range, linear light in nits divided by 80 (as
/// scRGB has it), as a Radiance HDR file (RGBE, unencoded rows).
pub fn write_hdr(path: &Path, w: u32, h: u32, rgb: &[[f32; 3]]) -> Result<(), String> {
  let mut out = format!("#?RADIANCE\n# linear light, 1.0 = 80 nits (scRGB)\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n").into_bytes();
  out.reserve(rgb.len() * 4);
  for c in rgb {
    let m = c[0].max(c[1]).max(c[2]);
    if m < 1e-32 {
      out.extend_from_slice(&[0, 0, 0, 0]);
      continue;
    }
    // the mantissa and the shared exponent: m = f × 2^e with f in [0.5, 1)
    let e = m.log2().floor() as i32 + 1;
    let s = 256.0 / (2f32).powi(e);
    out.extend_from_slice(&[(c[0] * s).min(255.0) as u8, (c[1] * s).min(255.0) as u8, (c[2] * s).min(255.0) as u8, (e + 128).clamp(0, 255) as u8]);
  }
  write(path, &out)
}

/// Windows' own fonts folder.
pub fn windows_font(name: &str) -> Option<Vec<u8>> {
  let dir = std::env::var_os("WINDIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("C:\\Windows"));
  std::fs::read(dir.join("Fonts").join(name)).ok()
}

fn why(e: &std::io::Error) -> String {
  match e.kind() {
    std::io::ErrorKind::NotFound => "no such file".into(),
    std::io::ErrorKind::PermissionDenied => "access is denied".into(),
    _ => e.to_string(),
  }
}
