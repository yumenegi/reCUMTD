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

Rodriguez et al. (2023), DOI [10.1016/j.trc.2023.104308](https://doi.org/10.1016/j.trc.2023.104308), trains a deep cooperative controller for holding and stop-skipping. That full system is **not implemented here**. Holding-only tabular learners and an optional CPU neural learner are available. The neural learner uses PyTorch; the tabular learners do not require it.

Learners are selected through `--learner`:

- `legacy` (default) preserves the original shared Q-table, discretized front/rear gaps and load, six holds, and local spacing reward. It writes `rl-policy.json`.
- `contextual` is an experimental stop-aware learner. Its sparse table additionally distinguishes the control stop and three-hour local service-time period. It writes `rl-contextual.json`. Six actions remain equally spaced between zero and the hold limit.
- `neural` is an optional experimental CPU Double DQN, writing `rl-neural.json`. PyTorch is loaded only for this option. `./run.sh` enables the extra automatically; with uv use `uv run --extra neural sim ...`.

The neural policy uses normalized continuous front/rear gaps, load fraction, stop position, sine/cosine local service time, timetable deviation and scheduled headway. Its 8→64→64→6 ReLU network has 5,126 parameters (20,504 bytes of float32 weights; framework and replay memory are additional). A 10,000-transition array replay buffer, batches of 64, Adam at 0.0003, Huber loss, gradient clipping at 10 and a discount of 0.9 are used. Training updates occur every four transitions after replay has 64 samples; the target network is copied every 250 gradient updates. Double DQN selects the next action with the online network and evaluates it with the target network, following [van Hasselt et al.](https://arxiv.org/abs/1509.06461); implementation mechanics also follow the [official PyTorch DQN example](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html). These choices are not a reproduction of the Rodriguez transit study.

The neural and contextual learners share the same immediate reward, realized next-control gap penalty, demand/travel variation, epsilon schedule and held-out checkpoint selection described below. Neural transitions follow each bus's successive control decisions. Terminal transitions do not bootstrap, and boundary states without a predecessor or follower permit only zero holding, including in target calculation. Evaluation does not retain replay, construct an optimizer or modify weights. Saved weights are validated for shape and finite values and serialized as JSON rather than pickle. Optimizer/replay state is not saved, so explicit training starts fresh. CPU initialization uses an isolated seeded RNG. No GPU is required by this implementation.

Unlike the contextual learner, neural checkpoint zero is the initial untrained network. If validation selects it, the UI says **Untrained neural policy (learning not selected)**. A selected trained network remains experimental and must be compared against the formula-based baselines on separate evaluation seeds. The default remains the legacy learner.

The contextual learner initializes unseen states with a transparent one-step cost model. With normalized forward and rear gaps `f`, `b`, normalized hold `h`, and load fraction `l`, the immediate reward is `(f² + b² - (f+h)² - max(0,b-h)²)/2 - 0.2*l*h`. When a bus reaches its next control, its preceding action also receives a penalty `0.5*(realized_forward_gap/target - 1)²`. This uses an actual simulated downstream observation instead of evaluating the preceding decision solely on forecasts. TD updates use learning rate 0.1 and discount 0.9; terminal updates occur at episode end. Exploration decays from 0.4 to a floor of 0.03. These are implementation choices, not settings reproduced from a paper.

During contextual training, demand and running-time multipliers vary independently between 0.85 and 1.15 of the requested base scenario. Demand is capped when necessary to satisfy the dwell model's stability constraint. The randomization factors, seed, base scenario and training rewards are saved with the model. Fixed-scenario legacy training remains available as a baseline.

Before training, and every 50 episodes plus the final episode, the contextual learner is evaluated greedily on four fixed validation seeds. The checkpoint with the lowest cost index is retained. The index is `IU random-arrival wait proxy + route-wide onboard holding passenger-seconds / boardings`. This combines quantities with different spatial scopes and excludes denied boarding; it is an explicitly approximate selection criterion, not total measured passenger journey time. The final report shows the validation cost curve and selected checkpoint.

Checkpoint zero is the analytical prior without learned updates. It is eligible for selection. If training fails to improve validation cost, the CLI says so, the report labels the result **Spacing prior (learning not selected)**, and the saved Q-table is empty. For a learned checkpoint, unseen states still fall back to the analytical cost rule. The separate `analytical-prior` benchmark measures how much the learned corrections add, rather than attributing all performance to RL.

Training and validation environment seeds are drawn from separate `SeedSequence` streams derived from the training root seed. Different training roots therefore do not reuse shifted copies of the same environment sequence. Generated IDs are distinct exact JSON integers; all IDs are recorded in each model. Evaluation defaults to `seed`, and overlap with either training or validation is rejected. Greedy evaluation cannot update or populate the saved table. Model compatibility checks include learner version, calibration, scenario and controls. Models for the three learners are saved separately, and an explicit `train` command starts fresh. The first comparison with no saved model trains automatically; subsequent comparisons reuse it.

The physical engine still traverses stops and buses rather than processing all fleet events chronologically. TD transitions follow each bus's successive controls; the local observation is an approximation to the full fleet state. None of these learners implements the cited cooperative holding-and-stop-skipping system. Forecast quality, unknown demand and model validation remain limitations.

To compare training variability without confusing it with environment variability:

```bash
uv run python -m sim.benchmark --episodes 500 --replications 50
```

By default this trains the two tabular learners with independent root seeds 42, 43 and 44, evaluates each on the same 50 separate environment seeds in both directions, and includes no holding, two-sided gap balancing, the fleet hybrid, and the analytical prior. JSON/CSV files retain every training/evaluation seed and selected checkpoint. Summary intervals are conditional on a particular trained policy; the separate training-seed rows expose training variability. These are simulation development experiments, not validation on held-out real service days. Separate random seeds isolate stochastic realizations; they do not by themselves prevent model or policy overfitting.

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
