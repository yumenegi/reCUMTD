# Silver bunching lab

Measure observed Silver headways, simulate a one-way line, and compare holding policies with a no-control baseline. Python 3.14, managed by **uv**; no web service, GPU, or API key required.

```bash
./sync.sh               # get the newest published snapshots and GTFS archives
uv run sim             # calibrate, train the small RL baseline, compare, export
uv run sim serve       # http://localhost:8080/report.html
uv run sim figures     # print-ready PDFs + LaTeX table for the paper -> report/figs/
```

`./run.sh` is a convenience equivalent to `uv run sim`; it also finds the project-local uv installed during development. On this checkout, use `./run.sh` and `./run.sh serve`. The sync script also finds that local installation automatically.

Open `output/silver/report.html` directly for the offline interactive report. Calibration and RL are cached, so repeat comparisons are quick. All outputs are git-ignored. The first default run trains 200 episodes and evaluates 30 independent paired replications of every policy.

`output/silver/playback.html` is a standalone black-and-white SVG player without chart libraries. It replays the first evaluation seed with policy selection, speed, pause and timeline controls. Filled buses are not holding; outlines indicate holding. Motion between recorded stop events is interpolated along a schematic stop sequence. Run `./run.sh compare --play` to simulate and open it, or `./run.sh compare --open` for the full report containing the same player. Reduced-motion settings disable autoplay.

```bash
# Choose policies (no control is always included).
uv run sim compare --policies schedule headway daganzo-pilachowski --replications 100

# Southbound, separate outputs and model.
uv run sim compare --direction 1 --output output/southbound

# Change the scenario; separate output avoids reusing an incompatible RL model.
uv run sim compare --demand-scale 1.5 --max-hold-s 90 --output output/high-demand

# Train explicitly, then evaluate on separate environment seeds.
uv run sim train --episodes 1000 --output output/trained
uv run sim compare --output output/trained --replications 100

# Experimental stop-aware learner; original learner remains the default.
uv run sim train --learner contextual --episodes 500 --output output/contextual
uv run sim compare --learner contextual --output output/contextual --replications 100 --open

# Small optional CPU neural policy; run.sh automatically enables the neural extra.
./run.sh compare --learner neural --episodes 200 --output output/neural --open
# Equivalent uv invocation:
uv run --extra neural sim compare --learner neural --output output/neural --open

# Compare both learners over three training seeds and both directions.
uv run python -m sim.benchmark --episodes 500 --replications 50
# Include the neural learner in the same multi-seed benchmark:
uv run --extra neural python -m sim.benchmark --learners legacy contextual neural --episodes 200 --replications 30

uv run sim methods
uv run sim compare --help
uv run pytest
uv run ruff check src/sim tests
```

The initial calibrated case is **weekday daytime 13 Silver**, either direction, with Illini Union as the main control point and another control three stops downstream. Use `--controls IU:1,SPFLDGRGST:3` to choose northbound control stops. Existing `uv run python -m analysis.silver` measures 13/130 service; separate 130 calibration, shared corridors and fleet circulation are future extensions.

The comparison includes the seven closed-form methods in Berrebi et al.: naive schedule, naive headway, Daganzo, Xuan, Bartholdi–Eisenstein, Daganzo–Pilachowski, and Berrebi; both hybrid combinations; and a trainable tabular Q-learning holding policy. The **observed GTFS-RT baseline** and **simulated no-control baseline** have different roles: observations describe existing service, while policy effects use paired simulations with the same indexed random inputs. GTFS also supplies the scheduled headway target.

`--learner legacy` retains the original Q-table. `--learner contextual` adds stop/time context, varied demand and travel during training, downstream spacing feedback, and checkpoint selection on separate validation seeds. It saves `rl-contextual.json` separately from the original `rl-policy.json`. Missing models train automatically; existing compatible models are reused. Training starts fresh when explicitly requested. If learned updates fail validation, the contextual learner selects its analytical starting rule and the report says **Spacing prior (learning not selected)**. The selection cost is a waiting/holding proxy, not measured total passenger journey time.

`--learner neural` uses an experimental CPU Double DQN with continuous observations and a small 8→64→64→6 network (5,126 parameters). PyTorch is optional: ordinary commands neither require nor import it. The first neural run installs the extra; subsequent runs reuse the saved `rl-neural.json`. Models store plain JSON weights, architecture, seeds and validation results. Neural checkpoint zero is an untrained network, not an analytical rule, and is labeled accordingly if selected. Neither neural nor tabular training guarantees an improvement over the formula-based baselines.

The engine follows Bellei–Gkoumas' capacity-constrained, non-overtaking recurrence, triangular running times, Poisson arrivals, binomial alighting and arrivals during dwell. As in their §4, demand is stop-specific, here fitted to the GTFS-RT occupancy load profile, and origin dispatch is an AR(1) process fitted to first-stop headways. Every run prints how the no-control simulation compares with observed headways along the whole route (see [validation](docs/simulator.md#validation-against-observed-service)). This is a calibrated research framework with explicit assumptions, not a validated prediction of MTD policy benefits. Passenger turnover and dwell coefficients are assumed; predictions are simple causal estimates; RL is a holding-only prototype, **not** a replication of Rodriguez's deep multi-agent holding-and-stop-skipping system. See [model details and method coverage](docs/simulator.md).

| Module | Responsibility |
|---|---|
| `analysis/` | Existing read-only data access, GTFS calendars and inferred passages |
| `sim/calibrate.py` | Coverage filters, running-time fit and cached provenance |
| `sim/model.py` | Line dynamics and passenger accounting |
| `sim/policies.py` | Closed-form holding rules and hybrids |
| `sim/learning.py` | Q-learning, model persistence and compatibility checks |
| `sim/contextual.py` | Stop-aware experimental learner, randomization and validation |
| `sim/neural.py` | Optional CPU Double DQN, replay and target network |
| `sim/training.py` | Shared training variations, seed isolation and validation selection |
| `sim/benchmark.py` | Multi-seed comparison against the original learner and analytical prior |
| `sim/experiment.py` | Paired replications, metrics and confidence intervals |
| `sim/charts.py` | Interactive chart construction |
| `sim/report.py`, `sim/templates/` | CSV/JSON exports and offline page layout |
| `sim/cli.py` | Argument parsing and orchestration |

`uv run sim figures` reads a compare run's exports (default `output/silver`, never re-simulating) and writes IEEE-sized vector PDFs (for `\includegraphics`), matching SVGs (for slides, docs and the web; text is outlined, so they render the same everywhere) and `holding-summary.tex` to `report/figs/`. Files are deterministic, so regenerating unchanged figures produces no diff:

| File | Shows |
|---|---|
| `cv2-by-method.pdf` | Headway CV² at Illini Union per method, ranked, with observed service as a reference line |
| `off-target-headways.pdf` | Share of headways too close (bunched < 0.25H, close < 0.5H) and too far apart (> 1.5H) |
| `wait-change.pdf` | Paired change in mean passenger wait vs. no control |
| `holding-cost.pdf` | Holding added per bus trip |
| `tradeoff-by-family.pdf` | CV² against holding, one panel per family, other methods grey |
| `route-cv2-overview.pdf` | CV² along the route: no control and one method per family |
| `route-cv2-{schedule,headway,prediction,hybrid,learning}.pdf` | The same, all methods of one family |
| `trajectory-<method>.pdf` | Time–space diagram per method for one seed; holds and close pairs (h < 0.5H) marked |
| `validation-route-cv2.pdf` | Simulated no control vs. observed CV² at every stop |
| `validation-headway-distribution.pdf` | Simulated no control vs. observed h/H at Illini Union |
| `holding-summary.tex` | `table*` of CV, CV², bunched/gap shares, holding and Δ wait, with provenance comment |

[`report/figs/README.md`](report/figs/README.md) explains what each chart shows and how every number in it is calculated. Every per-method chart lists methods in the same order (most regular first). Color encodes the Berrebi et al. family (schedule, headway, prediction, learning); lines and markers within a family differ in dash or shape and are labelled directly. Add `png` to `--format` for raster copies, `--trajectories none daganzo-pilachowski rl` to change panels, and `--window 10 12` for fixed hours (default: the 2 h where no control bunches most). PDF metadata and the table record the snapshot, seeds and source hash. CV² is used because the random-arrival wait is `E[W] = mean(h)/2 · (1 + CV²)`.

Each experiment exports `results.json`, `summary.csv`, `replications.csv`, `iu-headways.csv` (every Illini Union headway, all seeds), `route-cv.csv` (per-stop CV per seed), `observed.csv`, and `example-events.csv`. Results record the snapshot name and SHA-256, dataset revision, GTFS versions and hashes, service dates, coverage exclusions, assumptions, seeds, runtime and simulator source hash. Snapshots are always opened read-only and immutable. Rerun `./sync.sh` before a new analysis; the simulator picks the newest local snapshot automatically.
