//! What a rule file says about drawing its states: the icons of `@ICONS` and the names of
//! `@NAMES`, read as Golly reads them (Golly's `layer.cpp` and `algos.cpp`).
//!
//! An icon set is one size of icon for every live state. Golly draws icons at three sizes, 7, 15
//! and 31 pixels a side (at 8, 16 and 32 pixels a cell); a file gives any of them as XPM images or
//! names one of Golly's built-in shapes. The sets a file does not give are `None` here (Golly
//! scales another size to make them).

use std::collections::HashMap;

/// The sizes of icon Golly draws: 7, 15 and 31 pixels a side, at 8, 16 and 32 pixels a cell.
pub const ICON_SIZES: [u32; 3] = [7, 15, 31];

/// One size of icon for each live state: `size × size` RGBA pixels, row by row.
///
/// An icon is drawn over the colour of state 0: a pixel of colour `rgb` and alpha `a` gives
/// `rgb · a + dead · (1 − a)` (with `a` from 0 to 255 as 0 to 1), which is Golly's picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IconSet {
  size: u32,
  /// the icons of states 1, 2, ... in turn
  rgba: Vec<[u8; 4]>,
}

impl IconSet {
  /// Pixels a side: 7, 15 or 31.
  pub fn size(&self) -> u32 {
    self.size
  }

  /// The icon of `state`, `size × size` pixels row by row; `None` for state 0, which has none,
  /// and for states the rule does not have.
  pub fn icon(&self, state: u32) -> Option<&[[u8; 4]]> {
    let n = (self.size * self.size) as usize;
    let i = (state as usize).checked_sub(1)?;
    self.rgba.get(i * n..(i + 1) * n)
  }
}

/// One of Golly's built-in shapes, named in an `@ICONS` section instead of XPM images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
  /// discs (Golly's default for the Moore neighbourhood)
  Circles,
  /// diamonds (for the von Neumann neighbourhood)
  Diamonds,
  /// hexagons on Golly's sheared lattice (for the hexagonal neighbourhood)
  Hexagons,
  /// the halves of a cell either side of its diagonal (for 4-state rules emulating a
  /// triangular neighbourhood: state 1 the lower left, 2 the upper right, 3 both)
  Triangles,
}

/// A rule's icons, as its `@ICONS` section gives them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Icons {
  /// the sets of 7, 15 and 31 pixels a side
  sets: [Option<IconSet>; 3],
  multicolour: bool,
  shape: Option<Shape>,
}

impl Icons {
  /// The set of `size` pixels a side (7, 15 or 31), `None` where the file gives none.
  pub fn set(&self, size: u32) -> Option<&IconSet> {
    let i = ICON_SIZES.iter().position(|&s| s == size)?;
    self.sets[i].as_ref()
  }

  /// The largest set given that is at most `pixels` a side: what a cell of so many pixels shows.
  pub fn fitting(&self, pixels: u32) -> Option<&IconSet> {
    self.sets.iter().rev().flatten().find(|s| s.size <= pixels)
  }

  /// The sets the file gives, smallest first.
  pub fn sets(&self) -> impl Iterator<Item = &IconSet> {
    self.sets.iter().flatten()
  }

  /// Whether the icons have colours of their own. If not (Golly's grayscale icons), every icon
  /// is a shape in its state's colour: its pixels' alpha is the shape's cover, from Golly's grey
  /// levels, and their colour the state's in the rule's palette, which a front end with colours
  /// of its own replaces. Multi-coloured icons are drawn as they are, their black pixels
  /// transparent. As Golly decides it, from the icons of 7 pixels a side.
  pub fn multicolour(&self) -> bool {
    self.multicolour
  }

  /// The built-in shape the file named, when it named one instead of giving XPM images. The
  /// library draws these shapes itself, close to Golly's own but not copies of them.
  pub fn shape(&self) -> Option<Shape> {
    self.shape
  }
}

/// The icons of an `@ICONS` section for a rule of `states` states coloured by `palette`, or
/// `None` when the section gives none that Golly would use.
///
/// As Golly reads it: blank lines and lines starting with `#` or `/` are skipped; a line `XPM`
/// starts an image whose strings are the lines that start with `"`; an image of a size other than
/// 7, 15 or 31 is skipped; an image's height is a multiple of its width, one icon per state from
/// state 1, the last icon serving the states beyond it; a later image of a size replaces an earlier
/// one; a line `circles`, `diamonds`, `hexagons` or `triangles` (4-state rules only) gives every
/// size of that shape. Golly warns of a malformed image and reads nothing after it; here the sets
/// complete before it are kept.
pub(crate) fn parse_icons(body: &str, states: u32, palette: &[[u8; 3]]) -> Option<Icons> {
  let live = states.saturating_sub(1);
  if live == 0 {
    return None;
  }
  let mut raw: [Option<Raw>; 3] = [None, None, None];
  let mut shape = None;
  let mut xpm: Option<Xpm> = None;
  for line in body.lines().map(|l| l.strip_suffix('\r').unwrap_or(l)) {
    if line.is_empty() || line.starts_with('#') || line.starts_with('/') {
      continue;
    }
    if line.starts_with('"') {
      let Some(x) = xpm.as_mut() else { continue };
      let Some(end) = line.rfind('"').filter(|&e| e > 0) else { break };
      match x.push(&line[1..end]) {
        Push::More => {}
        Push::Skip => xpm = None,
        Push::Done(r) => {
          let i = ICON_SIZES.iter().position(|&s| s == r.size).expect("a size Golly draws");
          raw[i] = Some(r);
          shape = None;
          xpm = None;
        }
        Push::Bad => break,
      }
      continue;
    }
    match line {
      "XPM" => {
        if xpm.is_some() {
          // an image without enough strings
          break;
        }
        xpm = Some(Xpm::default());
      }
      "circles" | "diamonds" | "hexagons" | "triangles" => {
        let s = match line {
          "circles" => Shape::Circles,
          "diamonds" => Shape::Diamonds,
          "hexagons" => Shape::Hexagons,
          _ => Shape::Triangles,
        };
        if s == Shape::Triangles && states != 4 {
          continue;
        }
        for (i, &size) in ICON_SIZES.iter().enumerate() {
          raw[i] = Some(draw(s, size));
        }
        shape = Some(s);
      }
      _ => {}
    }
  }
  if raw.iter().all(Option::is_none) {
    return None;
  }
  // Golly's test, on the icons of 7 pixels a side (made from a larger set where none is given)
  let small = raw[0].clone().or_else(|| raw[1..].iter().flatten().next().map(|r| r.sampled(7)));
  let multicolour = small.is_some_and(|r| r.icons(live).iter().any(|p| p[0] != p[1] || p[1] != p[2]));
  let sets = raw.map(|r| r.map(|r| r.finish(live, multicolour, palette)));
  Some(Icons { sets, multicolour, shape })
}

/// The names of an `@NAMES` section for a rule of `states` states, `""` for a state it does
/// not name. As Golly reads it: a line is a state's number and its name, the rest of the line;
/// blank lines, lines starting with `#` and states the rule does not have are skipped, and a later
/// line for a state replaces an earlier one.
pub(crate) fn parse_names(body: &str, states: u32) -> Vec<String> {
  let mut names = vec![String::new(); states as usize];
  for line in body.lines().map(|l| l.strip_suffix('\r').unwrap_or(l)) {
    if line.is_empty() || line.starts_with('#') {
      continue;
    }
    // (C's "%d %n%c": a number, any blanks, and at least one character more)
    let t = line.trim_start();
    let digits = t.strip_prefix(['+', '-']).unwrap_or(t);
    let len = digits.len() - digits.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    if len == 0 {
      continue;
    }
    let number = &t[..t.len() - digits.len() + len];
    let name = t[number.len()..].trim_start().trim_end();
    if name.is_empty() {
      continue;
    }
    if let Ok(s) = number.parse::<i64>() {
      if (0..states as i64).contains(&s) {
        names[s as usize] = name.to_string();
      }
    }
  }
  names
}

/// An image as the file gives it: `size` pixels wide, its icons one below another, a pixel's
/// colour `0xRRGGBB` (black for one Golly makes transparent).
#[derive(Clone)]
struct Raw {
  size: u32,
  pixels: Vec<u32>,
}

impl Raw {
  /// The icons of states 1 to `live`: as many as there are, the last repeated.
  fn icons(&self, live: u32) -> Vec<[u8; 3]> {
    let n = (self.size * self.size) as usize;
    let given = (self.pixels.len() / n).clamp(1, 255);
    (0..live as usize)
      .flat_map(|s| {
        let at = s.min(given - 1) * n;
        self.pixels[at..at + n].iter().map(|&c| [(c >> 16) as u8, (c >> 8) as u8, c as u8])
      })
      .collect()
  }

  /// Golly's smaller icons: every `in / out`-th pixel, from half that in.
  fn sampled(&self, size: u32) -> Raw {
    let (n, step) = (self.size as usize, (self.size / size) as usize);
    let off = step / 2;
    let count = self.pixels.len() / (n * n);
    let mut pixels = Vec::with_capacity(count * (size * size) as usize);
    for i in 0..count {
      for row in 0..size as usize {
        for col in 0..size as usize {
          pixels.push(self.pixels[i * n * n + (off + row * step) * n + off + col * step]);
        }
      }
    }
    Raw { size, pixels }
  }

  /// The icons as RGBA over state 0's colour (see [`IconSet`]).
  fn finish(&self, live: u32, multicolour: bool, palette: &[[u8; 3]]) -> IconSet {
    let n = (self.size * self.size) as usize;
    let rgba = self
      .icons(live)
      .chunks(n)
      .enumerate()
      .flat_map(|(s, icon)| {
        let colour = palette.get(s + 1).copied().unwrap_or([255, 255, 255]);
        icon.iter().map(move |&[r, g, b]| match (r, g, b) {
          (0, 0, 0) => [0, 0, 0, 0],
          _ if multicolour => [r, g, b, 255],
          // a grey level is how much of the state's colour covers state 0's (Golly reads red)
          _ => [colour[0], colour[1], colour[2], r],
        })
      })
      .collect();
    IconSet { size: self.size, rgba }
  }
}

/// An XPM image being read, string by string.
#[derive(Default)]
struct Xpm {
  size: u32,
  height: u32,
  colours: u32,
  chars: usize,
  map: HashMap<String, u32>,
  pixels: Vec<u32>,
  strings: u32,
}

enum Push {
  More,
  /// a size Golly does not draw: the rest of the image is skipped
  Skip,
  Done(Raw),
  Bad,
}

impl Xpm {
  /// The next string of the image, without its quotes.
  fn push(&mut self, s: &str) -> Push {
    if self.strings == 0 {
      let v: Vec<u32> = s.split_whitespace().take(4).map_while(|t| t.parse().ok()).collect();
      let &[w, h, colours, chars] = v.as_slice() else { return Push::Bad };
      if w == 0 || h == 0 || colours == 0 || h % w != 0 || !(1..=2).contains(&chars) {
        return Push::Bad;
      }
      if !ICON_SIZES.contains(&w) {
        return Push::Skip;
      }
      (self.size, self.height, self.colours, self.chars) = (w, h, colours, chars as usize);
    } else if self.strings <= self.colours {
      // a colour: its pixel's characters, a blank, `c #RRGGBB` or `c #RRRRGGGGBBBB`
      let Some(key) = s.get(..self.chars) else { return Push::Bad };
      if s.as_bytes().get(self.chars) != Some(&b' ') {
        return Push::Bad;
      }
      let rest = &s[self.chars + 1..];
      let hex = |t: Option<&str>| t.and_then(|t| u32::from_str_radix(t, 16).ok()).unwrap_or(0);
      let colour = match rest.strip_prefix("c #") {
        Some(h) if rest.len() == 9 => hex(h.get(..6)),
        // sixteen bits a channel: the upper eight
        Some(h) => (hex(h.get(0..4)) >> 8) << 16 | (hex(h.get(4..8)) >> 8) << 8 | hex(h.get(8..12)) >> 8,
        None => 0,
      };
      self.map.insert(key.to_string(), colour);
    } else {
      // a row of pixels
      if s.len() != self.size as usize * self.chars {
        return Push::Bad;
      }
      for k in 0..self.size as usize {
        let Some(&c) = s.get(k * self.chars..(k + 1) * self.chars).and_then(|key| self.map.get(key)) else { return Push::Bad };
        self.pixels.push(c);
      }
    }
    self.strings += 1;
    if self.strings == 1 + self.colours + self.height {
      return Push::Done(Raw { size: self.size, pixels: std::mem::take(&mut self.pixels) });
    }
    Push::More
  }
}

/// A built-in shape at `size` pixels a side, as grey levels: each pixel's share of the shape,
/// from 16 × 16 samples (discs and hexagons, edged in grey as Golly's are), or whether its centre
/// is in the shape (diamonds and triangles, which Golly draws without grey).
fn draw(shape: Shape, size: u32) -> Raw {
  let n = size as f64;
  // the margin Golly's discs and diamonds leave: none at 7 pixels, one at 15, two at 31
  let c = n / 2.0;
  let r = c - (size / 15) as f64;
  let inside = |x: f64, y: f64, state: u32| -> bool {
    match shape {
      Shape::Circles => (x - c).powi(2) + (y - c).powi(2) <= r * r,
      Shape::Diamonds => (x.floor() + 0.5 - c).abs() + (y.floor() + 0.5 - c).abs() <= r,
      // the cell of a lattice point on Golly's sheared lattice (whose neighbours are the four
      // orthogonal ones and those at (-1, -1) and (1, 1)), as large as the icon allows
      Shape::Hexagons => {
        let (u, v) = (x / n - 0.5, y / n - 0.5);
        (u + v).abs() <= 0.75 && (2.0 * v - u).abs() <= 0.75 && (2.0 * u - v).abs() <= 0.75
      }
      Shape::Triangles => {
        let (i, j) = (x.floor(), y.floor());
        match state {
          1 => j > i,
          2 => i > j,
          _ => i != j,
        }
      }
    }
  };
  let icons = if shape == Shape::Triangles { 3 } else { 1 };
  const K: u32 = 16;
  let mut pixels = Vec::with_capacity((icons * size * size) as usize);
  for state in 1..=icons {
    for py in 0..size {
      for px in 0..size {
        let mut hits = 0u32;
        for sy in 0..K {
          for sx in 0..K {
            let (x, y) = (px as f64 + (sx as f64 + 0.5) / K as f64, py as f64 + (sy as f64 + 0.5) / K as f64);
            hits += inside(x, y, state) as u32;
          }
        }
        let g = (hits * 255 + K * K / 2) / (K * K);
        pixels.push(g << 16 | g << 8 | g);
      }
    }
  }
  Raw { size, pixels }
}

#[cfg(test)]
mod tests {
  use super::*;

  const TWO: &str = "XPM\n/* width height num_colors chars_per_pixel */\n\"7 14 2 1\"\n/* colors */\n\". c #000000\"\n\"A c #FFFFFF\"\n/* icon for state 1 */\n\"A......\"\n\".A.....\"\n\"..A....\"\n\"...A...\"\n\"....A..\"\n\".....A.\"\n\"......A\"\n/* icon for state 2 */\n\"......A\"\n\".....A.\"\n\"....A..\"\n\"...A...\"\n\"..A....\"\n\".A.....\"\n\"A......\"\n";

  /// Golly's example of two 7x7 icons: grayscale, one per state, the last repeated.
  #[test]
  fn golly_example() {
    let pal = [[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]];
    let ic = parse_icons(TWO, 4, &pal).expect("icons");
    assert!(!ic.multicolour());
    assert!(ic.set(15).is_none() && ic.set(31).is_none());
    let s = ic.set(7).unwrap();
    assert!(s.icon(0).is_none() && s.icon(4).is_none());
    let one = s.icon(1).unwrap();
    assert_eq!(one[0], [255, 0, 0, 255]);
    assert_eq!(one[1], [0, 0, 0, 0]);
    assert_eq!(s.icon(2).unwrap()[6], [0, 255, 0, 255]);
    // state 3 has the last icon in its own colour
    assert_eq!(s.icon(3).unwrap()[6], [0, 0, 255, 255]);
    assert_eq!(ic.fitting(16).map(IconSet::size), Some(7));
    assert!(ic.fitting(6).is_none());
  }

  #[test]
  fn colours_sizes_and_errors() {
    let pal = [[9, 9, 9], [200, 100, 50]];
    // a grey is a cover; sixteen-bit colours keep their upper eight bits; two characters a pixel
    let grey = "XPM\n\"7 7 2 2\"\n\".. c #000000\"\n\"ab c #8080FFFF8080\"\n".to_string() + &"\"ab..ab..ab..ab\"\n".repeat(7);
    let ic = parse_icons(&grey, 2, &pal).unwrap();
    assert!(ic.multicolour());
    assert_eq!(ic.set(7).unwrap().icon(1).unwrap()[0], [0x80, 0xff, 0x80, 255]);
    let grey = "XPM\n\"7 7 2 1\"\n\". c #000000\"\n\"g c #404040\"\n".to_string() + &"\"g......\"\n".repeat(7);
    let ic = parse_icons(&grey, 2, &pal).unwrap();
    assert!(!ic.multicolour());
    assert_eq!(ic.set(7).unwrap().icon(1).unwrap()[0], [200, 100, 50, 0x40]);
    // a size Golly does not draw is skipped, and so is a set with a wrong row
    let odd = "XPM\n\"8 8 1 1\"\n\". c #000000\"\n".to_string() + &"\"........\"\n".repeat(8);
    assert!(parse_icons(&odd, 2, &pal).is_none());
    let bad = "XPM\n\"7 7 1 1\"\n\". c #FFFFFF\"\n\"......\"\n";
    assert!(parse_icons(bad, 2, &pal).is_none());
    // a built-in shape; triangles only for 4 states
    let ic = parse_icons("circles\n", 3, &pal).unwrap();
    assert_eq!(ic.shape(), Some(Shape::Circles));
    assert_eq!(ic.sets().map(IconSet::size).collect::<Vec<_>>(), ICON_SIZES);
    let c = ic.set(31).unwrap().icon(1).unwrap();
    assert_eq!(c[15 * 31 + 15][3], 255, "the centre is covered");
    assert_eq!(c[0][3], 0, "the corner is not");
    assert!(parse_icons("triangles\n", 3, &pal).is_none());
    let t = parse_icons("triangles\n", 4, &[[0; 3]; 4]).unwrap();
    let s = t.set(7).unwrap();
    assert_eq!((s.icon(1).unwrap()[6 * 7][3], s.icon(1).unwrap()[6][3]), (255, 0));
    assert_eq!((s.icon(2).unwrap()[6 * 7][3], s.icon(2).unwrap()[6][3]), (0, 255));
  }

  #[test]
  fn names() {
    let n = parse_names("# WireWorld\n0 empty\n1 electron head\n\n2  electron tail  \n7 none\n3\n3 copper wire\n", 4);
    assert_eq!(n, ["empty", "electron head", "electron tail", "copper wire"]);
    assert_eq!(parse_names("1 x\n", 3), ["", "x", ""]);
  }
}
