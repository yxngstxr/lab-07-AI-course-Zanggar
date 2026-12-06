# DECOMPOSITION — the task in named parts, before any code
 
**The task:** given the shop, obtain an ordering policy by each of three routes (order-up-to sweep,
value iteration, Q-learning), score all three by one rule, see what changes when one condition of the
shop changes, and recommend one route in writing.
 
Notation used below: the shop has stock levels 0..10, so `n_states = 11`; an order is 0..10 units, so
`n_actions = 11`. An order `a` is *legal* in state `s` only if `s + a <= 10` (capacity).
 
## 1. The subproblems
 
I split the task into seven subproblems. S1 and S2 are shared infrastructure, S3–S5 are the three
routes, S6–S7 turn their outputs into evidence and a decision.
 
| # | Subproblem | What it does |
|---|---|---|
| S1 | **Shop model** | Describes one day of the shop (stock, order, random demand → reward, next stock) and, from that, the full model: transition probabilities `P` and expected rewards `R`, plus the legality mask. Has one switchable condition: the delivery fee `K`. |
| S2 | **Scoring rule** | Takes any policy and returns one number: its exact expected discounted return from start stock 5 in an endless shop with γ = 0.95. Regret = optimum − score. |
| S3 | **Route A: order-up-to sweep** | Simulates each rule "top the shelf up to S" for S = 0..10 and keeps the S with the best simulated return. Needs only a simulator. |
| S4 | **Route B: value iteration** | Repeats the Bellman optimality backup over the whole table `(P, R)` until `V` stops changing, then takes the greedy policy. Needs the model, uses no days. |
| S5 | **Route C: Q-learning** | Lives in the simulated shop day by day, chooses orders ε-greedily and updates one entry `Q(s, a)` per day. Never sees `P` or `R`. Returns the greedy policy of its final `Q`. |
| S6 | **Controlled comparison** | Runs S3–S5 on the same shop, the same γ and the same ten seeds, scores all with S2, and reports regret, spread across seeds (sd/min/max) and cost (days, backups, seconds). Runs this twice: on the lecture shop (`K = 0`) and on a shop with a chosen fee `K > 0`; then gives S3 and S5 equal budgets of days (1,000 … 100,000). |
| S7 | **Decision and justification** | Turns the numbers from S6 into a recommendation: which route for which kind of shop manager (has a model or not, how many days they can afford), and the limits of that claim. |
 
**Overlap.** No two subproblems do the same work. S2 is the *only* place a policy gets a score; S3–S5
only *produce* policies (the sweep uses simulation to *choose* S, but its final policy is still scored by
S2). S6 only *orchestrates and aggregates*; it contains no learning. S1 is the only place the shop's rules
live, so a change of fee happens in exactly one place.
 
**Completeness check.** A reader can check coverage by mapping each phrase of the task sentence to a
subproblem: "the shop" → S1; "obtain a policy by each of three routes" → S3, S4, S5; "score all three by
one rule" → S2; "see what changes when one condition changes" → S6 (fee `K`, budgets); "recommend one
route in writing" → S7. Every phrase has exactly one owner, and every subproblem owns at least one phrase.
 
**Could the set be smaller?** S3–S5 could be merged into one "get a policy" step, but they need different
inputs (simulator vs. model vs. experience) and that difference is exactly what the task compares, so
merging them would hide it. S2 is kept apart from S6 because the scoring rule must be identical and
independent of any route; if each route scored itself, the comparison would not be fair. S1 and S2 could
be merged (both are "the shop"), but S1 is used by the routes while S2 must not be visible to them as a
training signal, so I keep them apart.
 
## 2. Inputs, outputs and data flow
 
| # | Input | Output |
|---|---|---|
| S1 | shop parameters (`capacity = 10`, price, unit cost, holding and shortage cost, demand distribution, `K: float ≥ 0`) | `day(stock: int, order: int, demand: int) → (reward: float, next_stock: int)`; `p_next: float[11, 11, 11]` indexed `[a, s, s']`, each row sums to 1; `reward: float[11, 11]` indexed `[s, a]`; `mask: bool[11, 11]` |
| S2 | shop (S1), `policy: float[11, 11]` (row `s` = probabilities of each order), `γ: float` | `score: float` (tenge); regret = `optimum − score` |
| S3 | simulator (S1), `γ`, episodes per level, `seed: int` | best level `S: int` and its policy `float[11, 11]`; days used |
| S4 | `p_next`, `reward`, `mask` (S1), `γ`, tolerance | `V: float[11]`, `Q: float[11, 11]`, greedy policy `float[11, 11]`; number of sweeps and backups; 0 days |
| S5 | simulator (S1), `mask`, `γ`, days `n_steps: int`, `seed: int`, step size `α` (decaying), `ε` | `Q: float[11, 11]` (illegal entries = −∞), greedy policy `float[11, 11]`; days used = backups = `n_steps` |
| S6 | policies and costs from S3–S5 for seeds 0–9, scores from S2, fee `K`, list of day budgets | tables of score mean/sd/min/max, regret, days, backups, seconds; `results.json` |
| S7 | tables from S6 | written recommendation (`JUSTIFICATION.md`) |
 
The two pieces I write myself have these interfaces:
 
- `bellman_backup(p_next[11,11,11], reward[11,11], mask[11,11], v[11], γ) → q[11,11]`,
  with `q[s, a] = R[s, a] + γ · Σ_{s'} P[a, s, s'] · v[s']`.
- `epsilon_greedy(q[11,11], s, ε, mask, rng) → a` (a legal order) and
  `q_update(q, s, a, r, s', α, γ, mask) → None`, which changes only `q[s, a]` towards
  `r + γ · max_{a' legal} q[s', a']`.
 
**Data flow** (in the order someone would build and run it):
 
```
S1 shop ──► model (P, R, mask) ──► S4 value iteration ──► policy_VI ─┐
   │                                                                 │
   ├──► simulator ──► S3 order-up-to sweep ──► policy_S ─────────────┼──► S2 score ──► S6 compare ──► S7 decide
   │                                                                 │        ▲
   └──► simulator ──► S5 Q-learning ─────────► policy_Q ─────────────┘        │
                                                                              │
        S4's score = optimum ─────────────────────────────────────────────────┘ (regret = optimum − score)
```
 
1. Build S1 for the chosen fee `K`. 2. Run S4 once → optimum. 3. Run S3 and S5 for each seed 0–9.
4. Score every policy with S2 and compute regret against step 2. 5. S6 aggregates; repeat 1–5 for
`K = 0` and the chosen `K > 0`, then for each day budget. 6. S7 reads the tables.
 
**Implementable in isolation.** Each row above names the types and shapes, so for example S4 can be
written and tested from `P`, `R` and `mask` alone, without knowing how S5 works. Tests that need no other
part: with `v = 0`, `q` must equal `R`; with `v = c` everywhere, `q = R + γc` (rows of `P` sum to 1);
`q_update` on a hand-made table must change exactly one entry by the expected amount.
 
**When the input is wrong or the result unusable:**
 
- S1: rejects parameters that make no sense (negative costs, demand probabilities not summing to 1).
- S4: if `V` has not settled after a maximum number of sweeps, stop and report non-convergence instead of
  returning a policy; if `q` has the wrong shape or non-finite legal entries, raise an error.
- S5: illegal orders are never chosen (masked to −∞, random choice only among legal orders); if a state
  was never visited, its row stays at the initial value and the greedy policy there is arbitrary —
  this shows up as a worse score, not a crash.
- S2: refuses a policy that puts probability on an illegal order or whose rows do not sum to 1.
- S6: if a route failed on some seed, report it rather than silently averaging fewer runs.
 
## 3. Constraints, assumptions and the reason for the split
 
**Constraints**
 
| Constraint | Applies to |
|---|---|
| May use `P` and `R`, but no days of experience | S4 |
| May use days of experience only; must not read `P` or `R` | S5 |
| May use the simulator, but only within the "order-up-to S" family of policies | S3 |
| Must be identical for every route: shop, γ = 0.95, start stock 5, endless-shop scoring rule | S2, S6 |
| Routes that use randomness run on the same ten seeds (0–9) | S3, S5, S6 |
| Only legal orders (`s + a ≤ 10`) | S3, S4, S5, S2 |
| A 100-day episode ending is truncation, not termination: the update still looks ahead | S5 |
| Fee `K` is the *only* condition changed in Part 4 | S1, S6 |
| Every number in the write-up must come from my own run | S7 |
 
**Assumptions**
 
- Demand is the same distribution every day and independent of the past (stationary) — matters for S1, and
  through it for S4 (the model is correct) and S5 (experience from day 1 is still valid on day 100,000).
- The model `P, R` given to value iteration is exact — matters for S4 and for using its score as the optimum
  in S2/S6.
- Ten seeds are enough to see the spread of a route — matters for S6 and S7.
- The supplied step-size schedule and ε (α = 0.5 decaying with half-life 50, ε = 0.2) are reasonable —
  matters for S5.
- A simulated day costs nothing, while a real day costs a real day — matters for S7, where the budget in
  days is part of the argument.
 
**Why this split.** It follows *what each route is allowed to know*. The three routes differ in their inputs
(model / simulator / experience), so each is its own subproblem with its own input contract, and
everything they must share (shop, scoring, seeds) is pulled out into S1, S2 and S6 so it is written once
and cannot drift between routes. This makes the comparison fair by construction.
 
**Alternative I rejected:** splitting by *pipeline stage* — "training" (all three routes together),
"evaluation" (each route evaluates its own policy, e.g. Q-learning by its average reward during learning,
the sweep by its simulated return) and "reporting". I rejected it because each route would then be scored
by a different, noisy rule, so differences between routes could come from the scoring and not from the
route. Having one exact scoring rule (S2) separate from all routes avoids that.
 
**The assumption that would hurt most if wrong** is that the model given to value iteration is exact and
the shop is stationary. My whole comparison uses value iteration's score as "the optimum". If the real
demand differed from `P`, value iteration would be optimal only for the wrong shop, regret would no longer
measure distance from the true best policy, and the model-free routes (S3, S5), which learn from the shop
itself, could actually be the better choice.
 
