# Model, methods and interpretation

## Scope and sources

Issue [#3](https://github.com/yumenegi/reCUMTD/issues/3) asks for the model in Bellei and Gkoumas, *Transit vehicles' headway distribution and service irregularity* (2010), DOI [10.1007/s12469-010-0024-7](https://doi.org/10.1007/s12469-010-0024-7). The full paper is `docs/literature/bellei_irregularities.pdf`. The implementation uses its Section 3 structure, not its hypothetical line's numerical parameters. The Silver static schedule and inferred movements provide the route-specific inputs.

Holding formulas come from Table 2 and Section 5.2 of Berrebi et al., *Comparing bus holding methods with and without real-time predictions* (2018), DOI [10.1016/j.trc.2017.07.012](https://doi.org/10.1016/j.trc.2017.07.012), available in `berrebi_holding_methods.pdf`. The supplied synthesis and bibliography provided research context; prompts or procedural instructions embedded in those documents are not project instructions.

## Calibration

1. Select the newest `data/snapshots/mtd-*.sqlite`, never the collector's live DB. Read it with `mode=ro&immutable=1`.
2. Resolve static GTFS versions by service date and active services via calendar plus date exceptions. Select Silver by route short name; use the regular `SILVER` route and direction-specific full pattern for this initial daytime case.
3. Reuse the existing vehicle/stop passage detector, which handles stuck trip IDs and fills short stop skips. It approximates departures from stop-ID transitions; it does not recover exact door opening times. Imputed observations are identified in exports.
4. Retain complete weekday collection windows on or after November 12, 2026. Exclude the known November 21–29 break, weekends, sparse early pings and days below Illini Union coverage threshold. Coverage is a count ratio, not proof that every event was matched; it can exceed 100%.
5. Remove headways and segment samples overlapping failed polls or collection gaps longer than 90 seconds. Use only adjacent, non-imputed stop passages for segment fitting.
6. Fit triangular running-time approximations using the 10th/50th/90th percentiles of inter-departure intervals, subtracting an assumed mean dwell. These quantiles are used as bounds/mode for a robust approximation, not maximum-likelihood triangular parameters. Stop intervals already contain dwell; subtracting it avoids simply adding dwell twice. GTFS supplies fallback intervals where fewer than ten samples exist, especially the terminal. Running-time/dwell separation is not identifiable from this feed alone.
7. Use a representative retained weekday's actual full-pattern departures, including nonuniform headways. Bootstrap origin timing offsets by matching observed origin departures to their nearest scheduled departure within half a headway. This is a bounded dispatch perturbation proxy, not measured trip delay, because trip IDs can be stale. Initial onboard load is zero (assumed).

The default northbound run currently retains November 12 and 13 from snapshot `mtd-20261116T222409Z.sqlite`; November 16 has an incomplete 08:00–17:00 collection window. Later data automatically changes this selection. Cache keys include snapshot identity, size/mtime, calibration version, direction, window, coverage and dwell assumptions. `--refresh` forces extraction again. The snapshot and GTFS hashes in results support auditing; a cache assumes published snapshot files are immutable.

## Engine

Each one-way trip starts at its GTFS departure plus a sampled origin perturbation. The engine advances between stop events without a per-second loop. For bus `m` and stop `n`, arrival is the maximum of its previous departure plus sampled running time, and the preceding bus's departure plus minimum clearance (Bellei equation 5). This prohibits overtaking and enforces a single sequential berth.

At each stop, passengers arriving since the preceding departure follow a Poisson draw. Alighting uses a binomial draw. A linear dwell model adds door, boarding and alighting times. The extension in equations 16–21 admits expected arrivals during dwell until capacity is reached; those arriving who cannot board remain in the queue. Fractional passenger mass is retained for this fluid extension, and binomial alighting applies to the integer part of load. Loads are conserved and all remaining riders alight at the terminal.

Default assumptions: 60-person capacity, 0.6 arriving passengers/minute at ordinary stops, 2.5 times that rate at Illini Union, 20% alighting probability, 5 seconds door time, 2 seconds/boarding, 1 second/alighting, and 2 seconds minimum clearance. These are transparent sensitivity inputs, not estimates from passenger counts. Occupancy categories alone cannot determine arrival rates or OD demand. Doors are closed during additional holding; new arrivals remain for the next bus. There is no explicit pedestrian signal model, correlated traffic process, fleet reuse or shared-route interaction.

## Holding policies

The controller acts when boarding is complete. Let `a` be that decision-ready time, `d_prev` the previous departure, `d_sched` the current scheduled departure, `H` the current scheduled headway, and `A_r` the predicted arrival of the r-th following bus. This adapts the comparison paper's arrival-time convention to **additional post-boarding holding**; results should not be represented as a numerical replication of that study. Every hold is clipped to `[0, max_hold_s]`, default 120 seconds per stop. The first bus has no invented predecessor. Prediction policies do not hold the last bus without a follower.

| CLI name | Additional hold before clipping |
|---|---|
| `none` | 0 |
| `schedule` | `d_sched - a` |
| `headway` | `H - (a - d_prev)` |
| `daganzo` | `(alpha + beta) * (H - (a - d_prev))` |
| `xuan` | `beta * (H - (a - d_prev)) + alpha * (d_sched - a)` |
| `bartholdi` | `max(H/2 - (a - d_prev), alpha * (A_1 - a))` |
| `daganzo-pilachowski` | `(alpha + beta) * (H - (a - d_prev)) - alpha * (H - (A_1 - a))` |
| `berrebi` | `(max_r((A_r-a)/r) - (a-d_prev)) / (1 + 1/r_star)` |
| `hybrid-1` | Bartholdi at Illini Union; Daganzo–Pilachowski at other controls |
| `hybrid-2` | Berrebi at Illini Union; Daganzo–Pilachowski at other controls |
| `rl` | Learned discrete holding action, described below |

`r_star` maximizes the Berrebi relative-arrival term; the first maximizer breaks ties. `alpha=0.5`, `beta=0.05` by default. A single global beta is used rather than estimating an empirical dwell/headway derivative for each control spacing. The Berrebi equation uses a degenerate joint distribution concentrated at point predictions; it does not implement the paper's uncertain particle-filter arrival model.

Predictions use each following bus's last departure known at decision time plus scheduled remaining time. Unstarted buses use their schedule. Estimates are floored at the current time and ordered. Future sampled travel/dwell realizations are never visible to the controller. Forecast errors therefore arise naturally; the estimator remains intentionally simple and can be replaced independently of policy formulas.

## Trainable policy

Rodriguez et al. (2023), DOI [10.1016/j.trc.2023.104308](https://doi.org/10.1016/j.trc.2023.104308), trains a deep cooperative controller for holding and stop-skipping. That full system is **not implemented here**. The available learner is a lightweight tabular Q-learning baseline for holding only, requiring no GPU or ML framework.

All buses share a table indexed by discretized forward headway, predicted backward headway and onboard load. Actions are six equally spaced holds from zero to the configured cap. Epsilon-greedy exploration decays from 0.9 to 0.05. Q updates use learning rate 0.15 and discount 0.9. The reward penalizes squared forward headway error, half the squared backward headway error, and an onboard holding penalty. It is a local proxy objective, not exact passenger journey time or a guarantee of improvement. Each bus's successive control-point decisions supply its temporal-difference transitions, with terminal updates at the end of each episode. Local headway/load observations approximate the full fleet state; this is not a chronological fleet-level deep-RL environment.

Models store all training seeds, actions, rewards, the Q table and a calibration/scenario/control fingerprint. Evaluation is greedy, with exploration disabled. Training environment seeds start at `1_000_000 + seed`; evaluation starts at `seed`. Any overlap or incompatible scenario/model is rejected. A model's performance must be assessed on evaluation replications; a rising training reward alone does not establish a service improvement.

## Evaluation and outputs

Each policy receives the same indexed random travel, dispatch and passenger/alighting inputs for each replication. Independent random streams avoid changes in policy branching shifting later exogenous inputs. The first two buses and last bus are excluded from headway statistics to reduce finite-horizon boundary effects. A common random seed does not force equal passenger counts after policies change arrival opportunities.

The observed baseline is descriptive existing service, which may already include operator control. The simulated no-control baseline is the counterfactual comparator. GTFS supplies the scheduled headway reference; neither baseline implies existing MTD buses are uncontrolled.

- Headway CV is `std(h)/mean(h)`. Residual CV is `std(h-H)/mean(H)`, also exported for consistency with the existing analysis package.
- Bunching is `h/H < 0.25`, close spacing `< 0.5`, and large gaps `> 1.5`.
- The random-arrival wait proxy is `E[h²]/(2E[h])`. It excludes denied boarding, transfers and passenger arrival coordination, so it is not an empirical passenger wait metric.
- Holding is total additional seconds per bus across controls. Onboard holding passenger-seconds, end queues and peak load are exported as additional cost/capacity diagnostics.
- The main report metrics refer to Illini Union. Route mean CV averages interior-stop CVs, so downstream control effects are also visible. A downstream hold cannot alter an upstream Illini Union outcome.
- Approximate 95% confidence intervals use 1.96 times the standard error across independent replications. Paired differences subtract no control **within each seed**. They measure simulation sampling variability, not structural, calibration or demand uncertainty. One replication has no interval.

`results.json` records provenance and scenario inputs. `replications.csv` preserves each seed, `summary.csv` stores means and interval half-widths, `observed.csv` records inferred real headways, and `example-events.csv` contains full trajectories for the first evaluation seed only. `report.html` embeds Plotly locally and requires no network. The optional preview server binds to `0.0.0.0:8080`.

Tests cover formula values, both hybrid branches, finite-horizon/cap handling, passenger conservation under high demand, capacity, ordering, deterministic runs, pairing, the regular-headway wait identity, RL updates and seed isolation, calendar exceptions, collection-error recovery and read-only snapshot access.
