//! A rule file as GHL builds it against `ca-rule`'s reading of the same `@TABLE`, on random
//! neighbourhoods: the first neighbourhoods where the two differ.
//!
//!     cargo run --release -p ghl --example rulediff -- RULE.table [samples]

use ghl::Rule;

fn main() {
  let args: Vec<String> = std::env::args().skip(1).collect();
  let path = &args[0];
  let samples: usize = args.get(1).map_or(1_000_000, |v| v.parse().unwrap());
  let rule = Rule::load(path).expect("a rule GHL reads");
  let text = std::fs::read_to_string(path).unwrap();
  let table = ca_rule::Table::parse(rule.name(), &text).expect("a table ca-rule reads");
  let cases = table.cases().expect("cases");
  let interp = ca_rule::table::Interp::new(&cases, table.states, table.cells());
  let mut scratch = vec![0u64; interp.words()];
  let nbhd = rule.neighbourhood();
  let order = nbhd.table_order();
  let fields = nbhd.fields();
  let n = rule.states() as u64;
  let mut s = 0x9E37_79B9_7F4A_7C15u64;
  let mut bad = 0;
  for _ in 0..samples {
    // neighbourhoods with many zeros, as in a sparse soup
    let mut tab = vec![0u8; order.len()];
    for v in tab.iter_mut() {
      s ^= s << 13;
      s ^= s >> 7;
      s ^= s << 17;
      *v = if s % 3 == 0 { ((s >> 20) % n) as u8 } else { 0 };
    }
    let a = interp.next(&tab, &mut scratch);
    let cells: Vec<u8> = fields.iter().map(|p| tab[order.iter().position(|q| q == p).unwrap()]).collect();
    let b = rule.next(&cells);
    if a != b {
      bad += 1;
      if bad <= 10 {
        println!("table order {:?}: ca-rule {a}, ghl {b}", tab);
      }
    }
  }
  println!("{bad} of {samples} neighbourhoods differ");
}
