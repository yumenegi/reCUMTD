# Pitch outline: 13/130 Silver holding pilot

Draft outline for the persuasive pitch. Written from `report/` (introduction, methodology, simulator results) as of the WIP draft. Items marked **TODO** need a number or decision the report does not yet have.

## Framing

| | |
|---|---|
| **Physical audience** | Classmates (students). They sit in as the secondary audience, so the pitch should work for people who ride the Silver. |
| **Report audience (primary)** | MTD service-planning and operations staff: technical, wants method and caveats. |
| **Pitch audience (secondary)** | **MTD Board of Trustees.** They approve pilots and budgets, answer to riders and the University, and do not read headway CVs. |
| **The ask** | Authorize a **time-limited field pilot** of one gap-based holding rule at Illini Union on the northbound 13 Silver, with fixed success criteria and a stop/continue review. Not system-wide deployment. |
| **Why a pilot, not a rollout** | The report shows holding improves spacing in simulation but does not show a net rider time saving (denied boarding and onboard delay are not modeled; only two days of calibration data). A pilot is the cheapest way to close that gap. |
| **Length (assumed)** | ~8-10 min, 9 content slides plus a title slide. **TODO:** confirm the time limit and adjust. |

**Shift from report to pitch:** the report asks "which strategy works best in simulation?". The pitch asks "should the Board spend a few weeks finding out whether it works on the street?". Method detail moves to backup slides. Lead with the rider experience, then the decision.

## Slide outline

### 1. Title
- "Fewer bunched buses at Illini Union: a pilot for the Silver"
- Names, course, date.
- *Speaker note:* one sentence stating the ask up front ("We are asking the Board to approve a pilot...") so the audience knows where the talk is going.

### 2. The rider's problem (hook)
- **Message:** the Silver is scheduled every 10 min, but riders often wait much longer and then get two buses at once.
- Open with a concrete scene: a student leaving class at Illini Union, Thursday Nov 12 at 09:47. Two northbound 13 Silver buses (2644 and 1350) left the Union 0.8 min apart on a 10-min schedule, with a third behind them.
- Visual: **`obs-bunched-pair`** (observed data, not simulation). The orange pair is the story; the other lines show buses that arrived on time. Walk the audience's eye from the pair to the gap behind them.
- Why the Board cares: UIUC-area stops are 61% of MTD daily ridership (2019 campus study); about 46,800 rides per weekday in early 2026. State the years honestly, since the report notes the figures cannot be combined.

### 3. Why it happens
- **Message:** bunching is not driver error; it is a feedback loop on frequent routes.
- Three-step diagram: bus runs late -> more waiting riders, longer loading -> bus falls further behind while the one behind catches up -> they arrive as a pair, then a long gap.
- Illini Union at class change stacks the conditions (surging demand, nine weekday routes).
- Keep to one diagram, no equations. Cite Bellei and Gkoumas, Berrebi et al.
- **Do not claim** that Silver amplifies bunching en route: the calibration found no detectable dwell feedback on the Silver, so irregularity is mostly inherited from the terminal. Say "bunching shows up by Illini Union" rather than "builds up along the route". **TODO:** decide whether this finding goes in the pitch (it makes the case for control at the origin/early stops) or stays in backup.

### 4. What we measured
- **Message:** this is based on MTD's own real-time feed, not a hypothetical.
- 10-second polling of the vehicle-position feed; stop departures inferred; compared with the published schedule.
- Headline numbers (13 Silver weekday daytime at Illini Union, both directions, 7 weekdays Nov 12-20 excluding the Thanksgiving break, 900 headways, snapshot `mtd-final.sqlite`; `uv run python -m analysis.silver`):
  - **4%** of headways bunched (34 of 900; < 25% of schedule, i.e. under about 2.5 min), **11%** close (101; < 50%, under about 5 min), **9%** large gaps (85; > 150%).
  - So **about 1 in 5** headways (186 of 900) is off-target one way or the other.
- Visual: **`obs-bunching-by-hour`**. Close or bunched share runs from 5% (08:00) to 16% (16:00), mostly 8-13% in between; large gaps peak at 16:00 (17%) and are also high at 10:00 and 14:00 (13%). 16:00 is the least regular hour. Otherwise the problem is spread across the day, not one rush; see the passing-period test below before attributing it to class changes.
- Visual: **`obs-headway-distribution`**. 13 weekday vs 130: 130 evenings and nights show no bunched headways, weekends about 2%. Bunching is a daytime, 10-minute, high-demand problem, which is where the Silver pilot would sit.
- Be upfront: seven weekdays, mid-November 2026, departure times inferred from position updates. Hourly bars hold about 75-90 headways each, so single-hour differences of a few points are noise.
- Visual (backup or this slide): **`obs-passing-periods`**. Tests whether bunching is more common in passing periods (:45 to :05 and :15 to :35). It is higher but not significantly: bunched (< 0.25H) 4.2% in passing periods vs. 2.1% otherwise (p = 0.20); close or bunched (< 0.5H) 11.1% vs. 9.5% (p = 0.53). With 746 headways over seven weekdays the answer is the same as with the first three days. Do **not** claim that bunching clusters at class changes; say "bunched buses are slightly more common in passing periods, but the data cannot confirm it", or leave it out. A pilot would collect the data to settle it.
- Day-to-day variation is large: bunched share by weekday is 8.5% (Thu Nov 12), 2.3%, 2.3%, 6.2%, 1.6%, 4.5% and 0.8% (Fri Nov 20). Say this out loud; a Board member will ask whether there is a typical day.
- Do not quote CV from `analysis.silver` (it uses std(observed - scheduled) / mean(scheduled), about 0.39 northbound over the seven weekdays). The report's CV is std(h) / mean(h) from the simulator export: 0.43 observed, northbound, Nov 12-13 (the simulation has not been rerun on `mtd-final.sqlite`).

### 5. What a fix looks like
- **Message:** holding means a bus waits briefly at a control stop until the gap ahead is right.
- Plain-language explanation of three rules, with the idea rather than the formulas:
  - *Schedule:* leave no earlier than the timetable says.
  - *Gap balancing (Daganzo-Pilachowski):* wait if the bus ahead left recently, with the following bus's gap in mind.
  - *Hybrid:* fleet-spacing rule at Illini Union plus gap balancing at the other control stop.
- Visual: trajectory plots `trajectory-none.pdf` vs `trajectory-headway.pdf`. Same day of simulated service, bunched vs. evenly spaced.
- One line: hold capped at 2 min per control stop.

### 6. What the simulation found
- **Message:** holding improves spacing, but there is a price, and the cheapest options are good enough to test.
- Table or the `tradeoff-by-family.pdf` panel, northbound at Illini Union:

  | Strategy | Headway CV | Added hold per bus |
  |---|---|---|
  | Observed (real service, Nov 12-13) | 0.434 | 0 s |
  | No holding (simulated) | 0.401 | 0 s |
  | Gap balancing (Daganzo-Pilachowski) | 0.351 | ~26 s |
  | Hybrid (fleet spacing + gap balancing) | 0.309 | ~61 s |
  | Restore scheduled gap | 0.308 | ~123 s |

- Takeaway: the hybrid gets the regularity of the scheduled-gap rule with about half the holding.
- Translate CV into minutes for a rider who arrives at random: expected wait is `(H/2)(1 + CV²)`, with H = 10 min.
  - No holding: ~5.8 min. Gap balancing: ~5.6 min. Hybrid: ~5.5 min. Scheduled gap: ~5.5 min.
  - So the saving is roughly 10-20 seconds per waiting rider. **TODO:** check these against `wait-change.pdf` and use the report's own numbers if they differ.
- Say plainly that the saving per rider is modest; the pitch is about reliability and a cheap test, not a transformation.
- Say that the simulated no-holding CV (0.401) is a little lower than observed (0.434), so the model is slightly optimistic about baseline regularity.

### 7. What we do not know (the case for a pilot)
- **Message:** the open questions are exactly what a pilot answers, so the Board is not buying a promise.
- Simulation, not street data. Riders already on board are delayed 26-123 s by holding; the wait estimate does not include denied boardings or that onboard cost, so net benefit is unproven.
- Real conditions that hurt past field trials (Berrebi et al. 2018): vehicle-location dropouts, unclear driver instructions, traffic signals.
- Learned (reinforcement-learning) controllers showed no consistent advantage over simple rules, so the pilot needs no new software complexity.
- Calibration used two days, and the model has no interaction with the other routes at Illini Union.

### 8. The ask: a scoped pilot
- **Message:** a small, reversible, measurable step.
- Proposed scope (all **TODO** until MTD staff confirm what is feasible):
  - Route/stop: northbound 13 Silver, weekday daytime, control at Illini Union (plus one other control stop if the hybrid is used).
  - Rule: gap balancing first (smallest hold, simplest to explain to drivers); hybrid as a second phase.
  - Duration: **TODO** (e.g., one academic-calendar block, avoiding break weeks) with a no-control comparison period.
  - Driver instruction: a clear on-board prompt or dispatcher message; cap of 2 min.
  - Data: reuse the existing vehicle-position feed; add passenger counts if any APC data exists (the report names missing counts as the main gap). **TODO:** ask MTD whether APC data exists on Silver buses.
- Cost: **TODO.** Do not invent a figure; either get an estimate from MTD or state it as "staff time and driver instruction, no new hardware" if that is true.

### 9. How we will judge it (success criteria)
- **Message:** the Board decides ahead of time what "worked" means.
- Continue if: Illini Union headway CV falls meaningfully (**TODO:** target, e.g., a stated fraction of the simulated 0.40 -> 0.35 gain); bunched headways (<25% of schedule) drop; added onboard delay stays under the cap; no rise in complaints or missed connections.
- Stop if: measured onboard delay or on-time problems outweigh waiting-time gains.
- Report back to the Board at the end of the pilot with a continue / adjust / stop recommendation.

### 10. Close
- Restate the ask in one sentence.
- Return to the opening scene: what the rider at Illini Union should see if the pilot works.
- Questions.

## Backup slides (for Q&A)

- B1. Simulation model: Bellei and Gkoumas transit-line operation model; Poisson arrivals, dwell-time equation, capacity limit. Calibrated on Nov 12-13 from snapshot `mtd-20261116T222409Z.sqlite`.
- B2. Validation: `validation-route-cv2.pdf`, simulated vs. observed CV² along the route. Same days used for calibration, so a check, not independent evidence. Also `validation-headway-distribution.pdf` and the simulated `trajectory-none.pdf` next to `obs-bunched-pair` (same layout, observed vs. simulated).
- B3. All nine strategies: `cv2-by-method.pdf`, `holding-cost.pdf`, `off-target-headways.pdf`.
- B4. Southbound results. **TODO:** the report text covers northbound only.
- B5. Learning-based controllers (tabular Q-learning, stop-aware, neural): why they are not recommended yet.
- B6. Data limits: inferred departures, assumed dwell coefficients and capacity, occupancy categories instead of counts.

## Anticipated Board questions

| Question | Short answer |
|---|---|
| Will drivers have to do something new? | Yes: hold at the control stop when prompted. This is why the pilot starts with the simplest rule and a cap. |
| Won't holding make riders already on the bus late? | Yes, by 26-61 s per bus in the recommended options. That cost is why a pilot, with measured outcomes, comes before any rollout. |
| Why not just add buses? | **TODO:** needs a cost comparison from MTD; outside the report's scope. |
| Does this work on other routes? | Unknown. Silver at Illini Union only; the model has no cross-route effects. |
| Is the data reliable? | Real MTD feed, seven normal weekdays (the simulation used two) and inferred departure times. |
| Was Nov 12 just a bad day? | It was the worst of seven weekdays (8.5% bunched; the others are 0.8-6.2%, median 2.3%). The simulator is calibrated on Nov 12-13 only, the worst day and a mild one, so it may be re-calibrated on all seven. |

## Open decisions for the team

1. Confirm the secondary audience (MTD Board of Trustees). Alternatives that fit the same data: UIUC Student Government or the University unit that funds campus transit service, asking them to request or co-fund the pilot. The slides would change little; the ask and the cost slide would.
2. Confirm the time limit for the pitch and trim backup content accordingly.
3. Decide which strategy to name in the ask (gap balancing alone vs. hybrid).
4. Align the data window. The pitch's observed figures use the seven weekdays Nov 12-13 and 16-20 from `mtd-final.sqlite` (`analysis.silver` coverage check, break days excluded); the simulator and the report still use Nov 12-13 from the older snapshot. Either say so on the slide or rerun `uv run sim` and `uv run sim figures` so the simulated numbers (slides 5-6) match. The report also needs the headline shares in section 4 (not yet in `report/`).
5. Write the report's results/conclusion first, since the pitch should not claim anything the report does not support.

## Figures

| Slide | File | Source |
|---|---|---|
| 2 | `report/figs/obs-bunched-pair.{pdf,svg}` | observed, `uv run python -m analysis.figures --pair "2026-11-12 09:47"` |
| 2 (alt) / 4 | `report/figs/obs-bunched-pair-week.{pdf,svg}` | observed, same command. Mon-Fri Nov 16-20, one tightest pair per day (1.0-4.0 min apart), all full-ping days |
| 4 | `report/figs/obs-bunching-by-hour.{pdf,svg}` | observed, same command |
| 4 | `report/figs/obs-headway-distribution.{pdf,svg}` | observed, same command |
| 4 / backup | `report/figs/obs-passing-periods.{pdf,svg}` | observed, same command |
| 5 | `report/figs/trajectory-none.svg`, `trajectory-headway.svg` | simulation, `uv run sim figures` |
| 6 | `report/figs/tradeoff-by-family.svg` | simulation |

Use the `.svg` files in slides; see `report/figs/README.md` for how each is calculated.

High-resolution JPEGs of these six are in `docs/pitch-figures/` (regenerate with `uv run python -m analysis.jpegs`).
Note that `tradeoff-by-family` plots CV², while the slide 6 table quotes CV. Use one or the other on the slide (CV² = 0.16 without holding, about 0.095 for the best rules).
