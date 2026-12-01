# Gate networks for every known rule table: a batch run

This folder is the batch kit for compiling every rule table we have into a bit-sliced gate network
and optimising each one as far as a time budget allows, on a machine with many cores. The results go
into the paper later.

## What is in the bundle

```
rulecircuits/
  bin/ruletable2netlist        the compiler, a static Linux executable (x86-64, needs nothing installed)
  bin/ruletable2netlist-v3     the same built for AVX2 CPUs (x86-64-v3); used automatically where it runs
  rules/                       the rule tables, one file per rule (.rule with a @TABLE section, or .table)
  seeds/                       per rule the smallest circuit known when the bundle was made (GHL's own
                               or an earlier batch's), to optimise further
  rules.tsv                    every table's source, states, neighbourhood, neighbourhood count and SHA-256
  run_circuits.py              the batch runner (Python 3.8+, standard library only)
  README.md                    this file
```

The tables are the four of von Neumann's family that GHL embeds (from `research/rules`), Golly 5.1's
rule tables and the extra tables of a Golly 3.2 installation (`Blocks_and_Walls`, `CompParticles`,
`LifeHistory`, `MRM`, `Particles`, `SimpleParticles`, `WWEJ3`, `WireWorldMarked`): 45 rules. Rule
files with only a `@TREE` cannot be compiled and are left out. Any other `.rule` or `.table` file
dropped into `rules/` is picked up.

## Running it

```
tar xzf rulecircuits.tar.gz
cd rulecircuits
python3 run_circuits.py --list            # what will run
python3 run_circuits.py                   # the live screen; in tmux or screen for a long run
```

Run it inside `tmux` (or `screen`) so that a dropped SSH connection does not end it. Without a
terminal (`nohup python3 run_circuits.py > run.log 2>&1 &`) it prints one line per event instead of
the screen.

Keys on the live screen: `q` stops after the running steps, `x` stops at once, `p` pauses starting
new steps, up/down (or `j`/`k`) scroll the list of rules. Ctrl-C works like `q`, twice like `x`.

**Interrupted runs continue where they left off.** Everything is kept in `out/state.json`, written
after each step. Start the same command again and it skips the finished steps and runs the
interrupted ones again; at most one slice per running rule is lost. Running two runners on one `out/`
folder is refused. To start a rule over: `--reset NAME`; to retry failed ones: `--retry-failed`.

### What a rule goes through

1. **built**: the table compiled as built, no optimisation. This is the "before" number.
2. **seed** (rules with a file in `seeds/`): the existing circuit checked against the table.
3. **slices**: the optimiser for `--slice` seconds at a time. The first slice starts from the table,
   later ones from the best network so far, and every `--fresh-every`'th starts from the table again
   with another random seed (different starts end in different minima: a fresh start took Nobili32
   from 825 to 186 gates). A rule stops after `--budget` seconds or after `--patience` slices in a
   row without a smaller network.
4. **final**: the best network checked against the table again (with `--golly BGOLLY`, also a random
   soup run in Golly and compared).

Every network the compiler writes has been compared with the table on every neighbourhood (by
enumerating up to 2^30 of them, above that by decision diagrams), and a step that does not end in
such a network counts as failed.

Rules with more than 2^25 neighbourhoods are optimised against a sample, and the replacements that
pass it are proven on all of them by decision diagrams (milliseconds a proof); where the network
differs anywhere, those replacements are undone and the neighbourhoods that show it join the sample. Up to 2^30 the final
network is also checked by enumeration, which is what makes `Perrier`, `Tempesti`, `Particles` and
`CompParticles` the slow ones. Above 2^30 (Moore rules of 11 states or more: `Blocks_and_Walls`,
`Circle`, `Display256`, `WWEJ3`, `WireWorldMarked` and the seven `Worm-*` rules) the diagrams are the
only full check. The batch of 2026-11-30 ran an older compiler, which had no diagrams: it compiled
those rules as built only, and for `Perrier`, `Tempesti` and `MarBlocks-7-rep` the enumeration found
every optimised network wrong somewhere off the sample, so that the network as built was kept.

### Options worth knowing

| option | default | |
|---|---|---|
| `--budget S` | 3600 | optimiser seconds per rule, at most |
| `--slice S` | 600 | length of one optimiser run: what an interruption can cost |
| `--patience K` | 3 | stop a rule after K slices without improvement |
| `--fresh-every K` | 3 | every K'th slice starts from the table again (0: never) |
| `--cores N` | all CPUs | jobs at once; each keeps about one core busy |
| `--per-rule N` | no limit | jobs of one rule at once when cores are idle (1: one at a time) |
| `--heavy-threads T` | cores/4 | threads a job of a rule with more than 2^27 neighbourhoods (`Perrier`, `Tempesti`, `Particles`, `CompParticles`) may use for its checks |
| `--only A,B` | | just these rules |
| `--golly PATH` | | bgolly, for the soup check in the final step |

**How the cores are used.** The optimiser itself runs on one thread; only the checks and the
simplification of the transitions use more. So every job counts as one core, and `--cores` jobs run
at once. Each rule first gets its next step; cores still idle then run further slices of rules that
are already optimising, beside the running ones, each from its own random seed (or from the best
network so far). These parallel slices count against the rule's `--budget` like any other, so a rule
reaches its budget sooner in wall-clock time and the long rules no longer leave cores idle at the end.
On a machine with simultaneous multithreading, `--cores` defaults to the logical CPUs; set it to the
physical cores if each slice should get a whole core to itself.

With the defaults, 45 rules take at most 45 hours of optimiser time, i.e. about 4 hours on 12 cores,
less where rules stop early. For a longer search run again with a larger `--budget` (and `--patience`):
finished rules that the new limits allow more slices continue from their best network and are checked
again at the end.

## What to bring back

The whole `out/` folder (`tar czf out.tar.gz out`):

* `out/results/NAME.netlist` (and `.wgsl`, `.rs`): the best network of every rule;
* `out/summary.tsv` / `summary.json`: one row per rule (states, neighbourhood, transitions before and
  after simplification, gates as built, the seed's gates, the best gates with AND/OR/XOR/NOT and
  depth, where the best came from, slices and optimiser seconds, what the final check covered);
* `out/logs/NAME.log`: every run of the compiler for that rule, with its command line;
* `out/state.json`: the full history, step by step.

## Building the bundle (on the development machine)

```
rustup target add x86_64-unknown-linux-musl     # once
bash research/batch/build_linux.sh
python research/tools/make_circuit_bundle.py    # writes research/out/batch/
```
