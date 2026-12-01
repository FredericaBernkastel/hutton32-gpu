// The gate networks of rule tables other than the canonical four, keyed by `table_key` of their
// `@TABLE` section; emitted by `emit_tables.py` from the netlists in `tables/`. Do not edit.

/// `(rule, table_key of its @TABLE section, netlist)`
pub(crate) const TABLE_CIRCUITS: &[(&str, u64, &str)] = &[
  ("Banks-I", 0xc89b61ea4c6decd1, include_str!("tables/Banks-I.netlist")), // 8 gates
  ("Banks-II", 0x9ed1de19b47c072b, include_str!("tables/Banks-II.netlist")), // 43 gates
  ("Banks-III", 0xdd2b5b04ef90ca70, include_str!("tables/Banks-III.netlist")), // 92 gates
  ("Banks-IV", 0x226500aedd3a408d, include_str!("tables/Banks-IV.netlist")), // 121 gates
  ("Blocks_and_Walls", 0x08bdf4c3be9b6bf3, include_str!("tables/Blocks_and_Walls.netlist")), // 333 gates
  ("Byl-Loop", 0x98bdcf59073e6125, include_str!("tables/Byl-Loop.netlist")), // 318 gates
  ("Chou-Reggia-1", 0x2c02fa5f4d7ba457, include_str!("tables/Chou-Reggia-1.netlist")), // 484 gates
  ("Chou-Reggia-2", 0x3c7f5248afe90e59, include_str!("tables/Chou-Reggia-2.netlist")), // 244 gates
  ("Circle", 0xd2d1586bc229af5d, include_str!("tables/Circle.netlist")), // 394 gates
  ("Codd", 0xd747e3812216fcc9, include_str!("tables/Codd.netlist")), // 540 gates
  ("Codd2", 0x888f808ecfafea3c, include_str!("tables/Codd2.netlist")), // 548 gates
  ("CompParticles", 0x3d1eeb7944307aba, include_str!("tables/CompParticles.netlist")), // 130 gates
  ("Devore", 0xef34f4f0bf120ec2, include_str!("tables/Devore.netlist")), // 1075 gates
  ("Evoloop-finite", 0x64d4f143f79cea9f, include_str!("tables/Evoloop-finite.netlist")), // 674 gates
  ("Evoloop", 0xe7932be0144a5738, include_str!("tables/Evoloop.netlist")), // 641 gates
  ("HPP", 0xe0e4b1929d03e75d, include_str!("tables/HPP.netlist")), // 27 gates
  ("Langtons-Loops", 0x0c98a0d4823f28d0, include_str!("tables/Langtons-Loops.netlist")), // 758 gates
  ("LifeHistory", 0xca38e2af82c0ba32, include_str!("tables/LifeHistory.netlist")), // 55 gates
  ("MRM", 0x536e431ed88240b9, include_str!("tables/MRM.netlist")), // 130 gates
  ("Particles", 0x9dde3fab6b1731fc, include_str!("tables/Particles.netlist")), // 205 gates
  ("Perrier", 0xb3b13380c10701d2, include_str!("tables/Perrier.netlist")), // 1895 gates
  ("SDSR-Loop", 0xa6b382a6d005c6f3, include_str!("tables/SDSR-Loop.netlist")), // 757 gates
  ("SimpleParticles", 0xc2b62e5887a762c2, include_str!("tables/SimpleParticles.netlist")), // 62 gates
  ("Tempesti", 0xeab5c49ad79f4687, include_str!("tables/Tempesti.netlist")), // 3287 gates
  ("WireWorld", 0x5d6df0b7999cf556, include_str!("tables/WireWorld.netlist")), // 41 gates
  ("WireWorldMarked", 0xf10adb4517b979a1, include_str!("tables/WireWorldMarked.netlist")), // 110 gates
  ("Worm-1040512", 0x47331ad9c84e384c, include_str!("tables/Worm-1040512.netlist")), // 272 gates
  ("Worm-1042015", 0x1b937733da653742, include_str!("tables/Worm-1042015.netlist")), // 259 gates
  ("Worm-1042020", 0x650a03c6e4ae894c, include_str!("tables/Worm-1042020.netlist")), // 263 gates
  ("Worm-1252121", 0x453fa264ce33e33c, include_str!("tables/Worm-1252121.netlist")), // 265 gates
  ("Worm-1525115", 0x8d0a417302ef5b0e, include_str!("tables/Worm-1525115.netlist")), // 245 gates
  ("Worm-complement", 0x3dc9c7129816ec15, include_str!("tables/Worm-complement.netlist")), // 41 gates
  ("WWEJ3", 0xb5e501d71bf10a6c, include_str!("tables/WWEJ3.netlist")), // 4210 gates
];
