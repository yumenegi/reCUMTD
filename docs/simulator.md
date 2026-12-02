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
6. Fit triangular running-time approximations: the 10th/50th/90th percentiles of inter-departure intervals, minus the expected dwell of the fitted demand, give the shape. The spread around the mode is then scaled so the triangular variance equals half the variance of consecutive buses' differences on that segment (removing conditions both buses share), less ping-timing noise (2·15²/12 s²). Finally the triangle is shifted so its mean matches the observed mean. Using the quantiles directly as hard bounds understated running-time variance about 2.4× along the route (60 s vs. 145 s standard deviation). The model then needed too much dwell feedback to reach observed downstream irregularity. Scales are exported as `segment_spread_scale`. Stop intervals already contain dwell; subtracting it avoids simply adding dwell twice. GTFS supplies fallback intervals where fewer than ten samples exist, especially the terminal. Running-time/dwell separation is not identifiable from this feed alone.
7. Use a representative retained weekday's actual full-pattern departures, including nonuniform headways. Origin deviations from the timetable are a stationary AR(1) process. Its standard deviation and lag-1 autocorrelation are fitted so that dispatch headways reproduce the observed headway variance and lag-1 autocovariance at the first stop past PAR, after removing the simulated running-time variance of that first segment. The mean deviation is the median offset from the nearest scheduled departure. The PAR passage itself is not used: the feed switches stop ID there while the bus is still loading. Independent offsets were used before. They forced a lag-1 headway correlation near −0.5 (observed −0.15 to −0.21) and, truncated at ±H/2, understated first-stop CV (0.28 vs. 0.39).
8. Demand follows Bellei and Gkoumas §4: stop-specific boardings and alighting shares rather than one uniform rate. The mean load leaving each stop is read from GTFS-RT `occupancy` at the next stop's passage (the last ping before leaving it). The feed's occupancy lags about 30 s, so a reading taken just after a departure misses boardings that are still being counted. Categories map to band midpoints: EMPTY 0, MANY_SEATS seats/4, FEW_SEATS 3·seats/4, STANDING (seats+capacity)/2, FULL capacity, with 38 seats and capacity 60 (assumed). At each interior stop at least `--alight-probability` (default 0.05) of arriving riders alight, more where the load falls; boardings make up the rest of the observed change. The load leaving PAR is the initial load.

The default northbound run currently retains November 12 and 13 from snapshot `mtd-20261116T222409Z.sqlite`; November 16 has an incomplete 08:00–17:00 collection window. Later data automatically changes this selection. Cache keys include snapshot identity, size/mtime, calibration version, direction, window, coverage and dwell assumptions. `--refresh` forces extraction again. The snapshot and GTFS hashes in results support auditing; a cache assumes published snapshot files are immutable.

## Engine

Each one-way trip starts at its GTFS departure plus a sampled origin perturbation. The engine advances between stop events without a per-second loop. For bus `m` and stop `n`, arrival is the maximum of its previous departure plus sampled running time, and the preceding bus's departure plus minimum clearance (Bellei equation 5). This prohibits overtaking and enforces a single sequential berth.

At each stop, passengers arriving since the preceding departure follow a Poisson draw. Alighting uses a binomial draw. A linear dwell model adds door, boarding and alighting times. The extension in equations 16–21 admits expected arrivals during dwell until capacity is reached; those arriving who cannot board remain in the queue. Fractional passenger mass is retained for this fluid extension, and binomial alighting applies to the integer part of load. Loads are conserved and all remaining riders alight at the terminal.

Default assumptions: 60-person capacity, 38 seats for the occupancy mapping, a 5% minimum alighting share (selected by the validation sweep below), 5 seconds door time, 2 seconds/boarding, 1 second/alighting, and 2 seconds minimum clearance. `--demand-scale` multiplies the fitted boarding rates. The load profile comes from occupancy, but turnover beyond the net load change, the category-to-passenger mapping and dwell coefficients are assumptions, not APC counts. On the 11-12/11-13 northbound calibration, loads build to about 20 riders through campus and drop most at Transit Plaza, not Illini Union. Doors are closed during additional holding; new arrivals remain for the next bus. There is no explicit pedestrian signal model, correlated traffic process, fleet reuse or shared-route interaction.

## Validation against observed service

Calibration fits only the origin (dispatch moments at the first stop) and the mean load profile. Everything downstream is a check. `results.json` → `validation` and `report/figs/validation.pdf` compare simulated no control with observed headways at every interior stop:

- **CV² profile.** Observed headway CV² is nearly flat along the route (0.15 at Penn & Maryland, 0.17–0.21 past Illini Union). The run printed after `uv run sim` reports the RMSE and bias of the simulated profile against it.
- **Dwell feedback.** The within-segment slope of segment time (running plus downstream dwell) on the leading headway. It is the mechanism Bellei and Gkoumas's model uses to turn irregularity into pairing. Observed Silver shows no detectable feedback (about −0.001 ± 0.004 s per second of headway), so headway irregularity on Silver is mostly inherited from the terminal rather than amplified en route.

The first calibration used one uniform arrival rate with 2.5× at Illini Union, independent dispatch offsets and quantile-bounded running times. It matched observed CV only at Illini Union: too regular upstream (CV 0.28 vs. 0.39) and too irregular downstream (0.53 vs. 0.41). Running-time noise was too small, and its dwell feedback slope (+0.026) compounded irregularity along the route instead.

Turnover, the minimum alighting share, is the least identified demand input: occupancy fixes only net load changes. It was chosen by sweeping it on snapshot `mtd-20261116T222409Z.sqlite` (11-12, 11-13; 30 replications):

| Minimum alighting share | Northbound CV² RMSE | Northbound feedback (obs. −0.0005 ± 0.0044) | Southbound CV² RMSE | Southbound feedback (obs. +0.0001 ± 0.0042) |
|---|---|---|---|---|
| 0 | 0.020 | +0.0003 | 0.021 | +0.0020 |
| **0.05** | **0.016** | **+0.0014** | **0.015** | **+0.0041** |
| 0.10 | 0.013 | +0.0029 | 0.022 | +0.0064 (outside) |
| 0.20 | 0.021 | +0.0065 (outside) | 0.057 | +0.0110 (outside) |

0.05 is the only value that keeps the simulated feedback inside the observed interval in both directions while fitting both CV² profiles. That implies light turnover: few riders board where the load does not rise. Rerun the sweep when more weekdays are available; two days give wide intervals on observed CV² (see the figure).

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

- Headway CV is `std(h)/mean(h)`; `cv2_h` is its square per replication (averaged over replications, so it is not the square of mean CV). It links directly to the wait proxy: `E[h²]/(2E[h]) = mean(h)/2 · (1 + CV²)`. Residual CV is `std(h-H)/mean(H)`, also exported for consistency with the existing analysis package.
- Bunching is `h/H < 0.25`, close spacing `< 0.5`, and large gaps `> 1.5`.
- The random-arrival wait proxy is `E[h²]/(2E[h])`. It excludes denied boarding, transfers and passenger arrival coordination, so it is not an empirical passenger wait metric.
- Holding is total additional seconds per bus across controls. Onboard holding passenger-seconds, end queues and peak load are exported as additional cost/capacity diagnostics.
- The main report metrics refer to Illini Union. Route mean CV averages interior-stop CVs, so downstream control effects are also visible. A downstream hold cannot alter an upstream Illini Union outcome.
- Approximate 95% confidence intervals use 1.96 times the standard error across independent replications. Paired differences subtract no control **within each seed**. They measure simulation sampling variability, not structural, calibration or demand uncertainty. One replication has no interval.

`results.json` records provenance and scenario inputs. `replications.csv` preserves each seed, `summary.csv` stores means and interval half-widths, `observed.csv` records inferred real headways, and `example-events.csv` contains full trajectories for the first evaluation seed only. `report.html` embeds Plotly locally and requires no network. The optional preview server binds to `0.0.0.0:8080`.

Tests cover formula values, both hybrid branches, finite-horizon/cap handling, passenger conservation under high demand, capacity, ordering, deterministic runs, pairing, the regular-headway wait identity, RL updates and seed isolation, calendar exceptions, collection-error recovery and read-only snapshot access.
