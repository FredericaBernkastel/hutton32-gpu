//! The values a command asks for in the palette (ui/spec.html, Palette and keys, "Values in the
//! palette"), read and refused before anything runs.

/// The universe is 2^62 cells a side: a count is at most that, a coordinate within half of it.
pub const MAX_COUNT: u128 = 1 << 62;
pub const HALF: i128 = 1 << 61;

/// Why a value was not taken: the sentence's middle part.
pub type Why = String;

fn digits(s: &str) -> Result<u128, Why> {
  let t: String = s.chars().filter(|c| *c != ',' && *c != '_').collect();
  if t.is_empty() || !t.chars().all(|c| c.is_ascii_digit()) {
    return Err(format!("{s} is not a whole number"));
  }
  t.parse::<u128>().map_err(|_| format!("{s} is past 2^62"))
}

fn factor(s: &str) -> Result<u128, Why> {
  let s = s.trim();
  if s.is_empty() {
    return Err("a number is missing".into());
  }
  if s.starts_with('-') {
    return Err(format!("{s} is negative"));
  }
  if s.contains('.') && !s.contains(['e', 'E']) {
    return Err(format!("{s} is a fraction"));
  }
  if let Some((b, e)) = s.split_once('^') {
    let (b, e) = (digits(b)?, digits(e)?);
    if e > 126 {
      return Err(format!("{s} is past 2^62"));
    }
    return b.checked_pow(e as u32).ok_or_else(|| format!("{s} is past 2^62"));
  }
  if let Some((m, e)) = s.split_once(['e', 'E']) {
    let e = digits(e)?;
    // a mantissa with a point: 1.5e6
    let (whole, frac) = m.split_once('.').unwrap_or((m, ""));
    let (w, f) = (digits(whole)?, if frac.is_empty() { 0 } else { digits(frac)? });
    if (frac.len() as u128) > e {
      return Err(format!("{s} is a fraction"));
    }
    let scale = 10u128.checked_pow((e - frac.len() as u128) as u32).ok_or_else(|| format!("{s} is past 2^62"))?;
    let m = w.checked_mul(10u128.pow(frac.len() as u32)).and_then(|x| x.checked_add(f)).ok_or_else(|| format!("{s} is past 2^62"))?;
    return m.checked_mul(scale).ok_or_else(|| format!("{s} is past 2^62"));
  }
  digits(s)
}

/// A count of generations: `65536`, `2^16`, `1e6`, `272*16`, `16 ticks` (with the pattern's
/// tick). A fraction, a negative, anything over 2^62 is refused.
pub fn count(text: &str, tick: Option<u64>) -> Result<u64, Why> {
  let mut t = text.trim().to_ascii_lowercase();
  let mut ticks = false;
  for suffix in ["ticks", "tick"] {
    if let Some(r) = t.strip_suffix(suffix) {
      t = r.trim().to_string();
      ticks = true;
      break;
    }
  }
  if t.is_empty() {
    return Err("no count was given".into());
  }
  let mut n: u128 = 1;
  for f in t.split(['*', '×']) {
    n = n.checked_mul(factor(f)?).ok_or_else(|| format!("{text} is past 2^62"))?;
    if n > MAX_COUNT {
      return Err(format!("{} is past 2^62", text.trim()));
    }
  }
  if ticks {
    let k = tick.ok_or_else(|| "the pattern has no tick; set it with Set the pattern's tick".to_string())?;
    n = n.checked_mul(k as u128).ok_or_else(|| format!("{text} is past 2^62"))?;
  }
  if n > MAX_COUNT {
    return Err(format!("{} is past 2^62", text.trim()));
  }
  Ok(n as u64)
}

fn coordinate(s: &str) -> Result<i64, Why> {
  let s = s.trim();
  let (neg, rest) = match s.strip_prefix('-') {
    Some(r) => (true, r),
    None => (false, s.strip_prefix('+').unwrap_or(s)),
  };
  let v = count(rest, None).map_err(|w| w.replace("is past 2^62", "is outside the universe"))? as i128;
  let v = if neg { -v } else { v };
  if !(-HALF..HALF).contains(&v) {
    return Err(format!("{s} is outside the universe, whose cells run from -2^61 to 2^61"));
  }
  Ok(v as i64)
}

/// A cell: `x,y`, each as a count is written, either negative.
pub fn cell(text: &str) -> Result<(i64, i64), Why> {
  let (x, y) = text.split_once(',').ok_or_else(|| format!("{} is not a cell; write it x,y", text.trim()))?;
  Ok((coordinate(x)?, coordinate(y)?))
}

/// A count that must be a power of two (the generations of a frame): its exponent.
pub fn power_of_two(text: &str) -> Result<u32, Why> {
  let n = count(text, None)?;
  if n == 0 || !n.is_power_of_two() {
    return Err(format!("{} is not a power of two", text.trim()));
  }
  Ok(n.trailing_zeros())
}

/// A soup's side, rule and seed: `512`, `512 B3/S23`, `512 B3/S23 7`.
pub fn soup(text: &str) -> Result<(u32, Option<String>, Option<u64>), Why> {
  let mut words = text.split_whitespace();
  let side = words.next().ok_or_else(|| "no side was given".to_string())?;
  let side = count(side, None)?;
  if !(1..=65536).contains(&side) {
    return Err(format!("a side of {side} cells; a soup is 1 to 65,536 cells a side"));
  }
  let rule = words.next().map(str::to_string);
  let seed = match words.next() {
    Some(s) => Some(count(s.trim_start_matches("seed"), None)?),
    None => None,
  };
  Ok((side as u32, rule, seed))
}

/// A number with at most `places` decimals, trailing zeros dropped: 1.5, 2.828.
pub fn decimal(x: f64, places: usize) -> String {
  let s = format!("{x:.places$}");
  if s.contains('.') {
    s.trim_end_matches('0').trim_end_matches('.').to_string()
  } else {
    s
  }
}

/// A scale by name, as `log2` of cells a pixel in 256ths of a power of two (negative: pixels a
/// cell, a whole number): `3 pixels a cell`, `3 px`, `1.5 cells a pixel`, `1.5`, `2^10.5`.
pub fn scale(text: &str) -> Result<i64, Why> {
  let t = text.trim().to_lowercase();
  let num = |s: &str| -> Result<f64, Why> { s.trim().replace(',', "").parse::<f64>().map_err(|_| format!("{} is not a scale", text.trim())) };
  for suffix in ["pixels a cell", "pixel a cell", "px a cell", "px"] {
    if let Some(n) = t.strip_suffix(suffix) {
      let n = num(n)?;
      if n < 1.0 || n.fract() != 0.0 || n > 64.0 {
        return Err("above one pixel a cell a scale is a whole number of pixels, 1 to 64".into());
      }
      return Ok(-(n as i64));
    }
  }
  let t = t.trim_end_matches("cells a pixel").trim_end_matches("cell a pixel").trim();
  let z = match t.split_once('^') {
    Some((b, e)) if b.trim() == "2" => num(e)?,
    Some(_) => return Err(format!("{} is not a scale", text.trim())),
    None => {
      let c = num(t)?;
      if c <= 0.0 {
        return Err(format!("{} is not a scale", text.trim()));
      }
      c.log2()
    }
  };
  if !(0.0..=62.0).contains(&z) {
    return Err("a scale is 1 to 2^62 cells a pixel, or 1 to 64 pixels a cell".into());
  }
  Ok((z * 256.0).round() as i64)
}

/// Digits grouped by threes: 1,048,576.
pub fn group(n: u64) -> String {
  let s = n.to_string();
  let mut out = String::with_capacity(s.len() + s.len() / 3);
  for (i, c) in s.chars().enumerate() {
    if i > 0 && (s.len() - i).is_multiple_of(3) {
      out.push(',');
    }
    out.push(c);
  }
  out
}

/// A rate as the state line prints it: grouped below a million, else `1.4 × 10^14` with the
/// exponent as raised digits (the face has no superscripts: [`Raised`]).
pub fn rate(r: f64) -> String {
  if !r.is_finite() || r <= 0.0 {
    return "0".into();
  }
  if r < 1e6 {
    return group(r.round() as u64);
  }
  let e = r.log10().floor() as i32;
  format!("{:.1} × 10^{e}", r / 10f64.powi(e))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn counts() {
    assert_eq!(count("65536", None), Ok(65536));
    assert_eq!(count("2^16", None), Ok(65536));
    assert_eq!(count("1e6", None), Ok(1_000_000));
    assert_eq!(count("272*16", None), Ok(4352));
    assert_eq!(count("16 ticks", Some(272)), Ok(4352));
    assert_eq!(count("1,048,576", None), Ok(1 << 20));
    assert!(count("1.5", None).is_err());
    assert!(count("-4", None).is_err());
    assert!(count("2^63", None).is_err());
    assert!(count("16 ticks", None).is_err());
    assert_eq!(count("2^62", None), Ok(1 << 62));
  }

  #[test]
  fn cells() {
    assert_eq!(cell("1024,-7"), Ok((1024, -7)));
    assert_eq!(cell("2^40,0"), Ok((1 << 40, 0)));
    assert_eq!(cell("-2^40, 3"), Ok((-(1 << 40), 3)));
    assert!(cell("2^61,0").is_err());
    assert!(cell("12").is_err());
  }

  #[test]
  fn rates() {
    assert_eq!(rate(1310.2), "1,310");
    assert_eq!(rate(1.4e14), "1.4 × 10^14");
    assert_eq!(group(1048576), "1,048,576");
  }
}
