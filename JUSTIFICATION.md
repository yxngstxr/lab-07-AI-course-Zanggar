# JUSTIFICATION — which route, and why
 
All numbers below are printed by my notebook (`lab07_three_routes.ipynb`) and stored in `results.json`.
Unless stated otherwise: endless shop, γ = 0.95, start stock 5, scored by `score_policy`; the two random
routes on the same ten seeds (0–9); Q-learning with α = 0.5 decaying as α / (1 + n/50), ε = 0.2; the
sweep with 30 episodes of 100 days per level (33,000 days). "Lecture shop" means fee K = 0; "fee shop"
means K = 400 tenge per delivery day.
 
## 1. What was held identical
 
**What I wrote and what was supplied.** I wrote three functions: `bellman_backup` (value iteration's
one-step lookahead `Q(s,a) = R(s,a) + γ Σ P(s'|s,a) V(s')`, with illegal orders set to −∞),
`epsilon_greedy` (a random legal order with probability ε, otherwise the legal order with the highest Q)
and `q_update` (moves `Q(s,a)` a step α towards `r + γ max_a' Q(s',a')`, the max taken over legal orders
only). Everything else was supplied: the shop, the scoring rule, the drivers (`run_value_iteration`,
`run_q_learning`, `run_order_up_to_sweep`), the decaying step size, the episode reset, and `compare_strategies`.
 
**Checks.** Both passed: `check_bellman_backup: all three tests passed` and `check_q_learning: all tests
passed` (cells c07, c10, and again in c21). `check_bellman_backup` tests that with V = 0 the backup equals R,
that with a constant V = 1000 it equals R + γ·1000 (so I sum over the next state with the right discount), and
that for an uneven V five (stock, order) pairs match an average computed directly from the shop's day rules.
`check_q_learning` tests the greedy choice at ε = 0, that ε = 1 draws only legal orders and spreads over
them, that at ε = 0.2 the greedy order is taken 80–93 % of the time, and that one update gives the exact
value 18.7 and changes no other entry. The checks do **not** test convergence, how ties between equal Q
values are broken, or whether the final policies are good: that is what Parts 3–4 measure.
 
**Held identical** for all three routes: the shop (`ShopParams`, printed in c03, and `ShopParams(order_fixed_cost=400)`
in c17), γ = 0.95 (`GAMMA`, c03), the scoring rule (`score_policy`, exact, no simulation noise), and the seeds
(`SEEDS = range(10)`, c03). `compare_strategies` (c12, c17) runs all three on the same objects.
 
**Not identical:** the information and the days each route used. Value iteration reads the model and uses
**0 days**; the sweep simulates **33,000 days**; Q-learning lives **100,000 days** (Parts 3 and 4b).
Part 4c removes part of this difference by giving the sweep and Q-learning the same budget, except at
1,000 days, where the sweep needs at least 2 episodes and used 2,200.
 
## 2. Why each route behaves as it does
 
**Value iteration — the Bellman optimality backup is a contraction.** Each backup shrinks the distance
between V and the optimal V* by at least a factor γ = 0.95. So V must converge, and the greedy policy of the
converged V is optimal for exactly the problem the scoring rule measures (endless shop, γ = 0.95). I
expected zero regret, and the run confirmed it on both shops: 386 sweeps (25,476 backups) on the lecture
shop, 24,354 backups on the fee shop, 0 days, about 0.03 s. Because the factor is 0.95, each sweep removes
only 5 % of the error, which is why hundreds of sweeps are needed even for 11 states.
*Where it stops applying:* it needs P and R. If the demand distribution given to it is wrong, or demand
changes over time, it is still "optimal", but for the wrong shop, and its policy would score below the
optimum of the real shop. With γ close to 1 it needs many more sweeps, and with a large state space
(many products, a large shelf) the table no longer fits in memory.
 
**Order-up-to sweep — searching a restricted family of policies.** The sweep can only return a rule
"top the shelf up to S". That is the right family when ordering has no fixed cost. Then it is best to top up
every day, so I expected the sweep to be optimal on the lecture shop, and it was: it picked level 4 on all
10 seeds, regret 0.0, the same policy as value iteration ("order up to 4 when stock ≤ 3"). A fixed fee per
delivery makes it worth waiting and ordering a larger batch, which no order-up-to rule can do. Part 4a shows
the loss growing with the fee: regret 0.0, 54.3, 352.1, 983.3, 1,896.2 and 2,864.5 for K = 0, 50, 100, 200,
300 and 400. At K = 400 value iteration's policy is "order up to 7 when stock ≤ 1" (wait, then order a large batch).
The sweep's best possible answer is order-up-to-4, with regret 2,864.5, and more days cannot fix this. In Part 4c the
sweep's regret stops at exactly 2,864.5 from 30,000 days on.
*Where it stops applying:* whenever the optimal policy lies outside the family, as here with any fee. With few
simulated days its choice of S is also noisy. At 2,200 and 9,900 days its mean regret (2,940.3 and 2,889.6)
is above 2,864.5, so some seeds picked a worse level.
 
**Q-learning — a sampled, model-free version of the same Bellman backup.** Each day gives one noisy
sample of `r + γ max Q(s',·)`, and averaging such samples with step sizes whose sum diverges while the
sum of their squares does not (α/(1 + n/50) behaves like 1/n) converges to Q*, provided every
(state, order) pair keeps being tried (ε = 0.2 ensures this). Because it uses the max over next orders, it
learns the optimal policy while acting ε-greedily (off-policy). So I expected regret to fall towards 0
with more days, and the spread across seeds to shrink. On the fee shop the mean regret fell from 408.8
(sd 404.4) at 1,000 days to 30.8 (sd 32.8) at 30,000 and 31.8 (sd 31.2) at 100,000, and the best seed
reached the optimum (max score 4,568.7 = optimum). Unlike the sweep, it can represent the "wait, then
batch" policy, which is why it beats the sweep on the fee shop. It did not reach exactly 0. The step sizes
become very small, and some high-stock states are rarely visited, so their Q values stay inexact.
*Where it stops applying:* real days are expensive (100,000 days ≈ 274 years), and while exploring it
deliberately makes random orders (20 % of days), which loses money in a real shop. If demand changes
over time, a decaying step size stops it adapting. With a large state space a table is impossible.
 
## 3. What was measured
 
**Conditions.** All scores are exact expected discounted returns from start stock 5 (γ = 0.95), so the only
randomness is in *which policy* a route returns. Q-learning: α = 0.5, half-life 50, ε = 0.2 (defaults, not
changed); 100,000 days in Parts 3/4b, 1,000–100,000 in 4c. Sweep: 30 episodes × 100 days × 11 levels in
Parts 3/4b, `max(2, days // 1100)` episodes in 4c. Seeds 0–9. Anyone can reproduce the numbers by running
the notebook top to bottom. The functions are deterministic given the seed.
 
**Lecture shop (K = 0), Part 3:**
 
| route | score mean | sd | regret mean | days | backups | sec/run |
|---|---|---|---|---|---|---|
| order-up-to sweep | 8,460.2 | 0.0 | 0.0 | 33,000 | 0 | 0.63 |
| value iteration | 8,460.2 | – | 0.0 | 0 | 25,476 | 0.03 |
| Q-learning | 8,421.0 | 41.5 (min 8,341.5, max 8,460.2) | 39.2 | 100,000 | 100,000 | 4.87 |
 
**Fee shop (K = 400), Part 4b** (optimum 4,568.7):
 
| route | score mean | sd | regret mean | days | backups | sec/run |
|---|---|---|---|---|---|---|
| order-up-to sweep | 1,704.2 | 0.0 | 2,864.5 | 33,000 | 0 | 0.62 |
| value iteration | 4,568.7 | – | 0.0 | 0 | 24,354 | 0.03 |
| Q-learning | 4,536.9 | 31.2 (min 4,467.1, max 4,568.7) | 31.8 | 100,000 | 100,000 | 4.64 |
 
**Equal budgets of days, fee shop (K = 400), Part 4c**, regret over 10 seeds:
 
| days | Q-learning mean | sd | max | sweep days used | sweep mean | sweep max |
|---|---|---|---|---|---|---|
| 1,000 | 408.8 | 404.4 | 1,098.2 | 2,200 | 2,940.3 | 3,371.8 |
| 3,000 | 110.4 | 94.5 | 342.7 | 2,200 | 2,940.3 | 3,371.8 |
| 10,000 | 144.2 | 171.6 | 446.1 | 9,900 | 2,889.6 | 3,115.7 |
| 30,000 | 30.8 | 32.8 | 101.6 | 29,700 | 2,864.5 | 2,864.5 |
| 100,000 | 31.8 | 31.2 | 101.6 | 99,000 | 2,864.5 | 2,864.5 |
 
**Why K = 400.** Part 4a shows the best order-up-to rule's regret rising steadily with the fee. K = 400 is
the fee in the table where the family of order-up-to rules is furthest from the optimum (2,864.5 tenge,
more than half of the optimum 4,568.7). A delivery then costs as much as the margin on two units
(margin 200 per unit), so batching orders clearly pays. I chose it to make the effect of the changed
condition unmistakable, far larger than any spread between seeds. The cost of this choice is discussed in §5.
 
**Why regret, not the score.** The score's level depends on the shop: the optimum is 8,460.2 at K = 0 but
4,568.7 at K = 400, and with large fees scores can become negative. A percentage of a negative number
means nothing. Regret measures every route against the same reference, the exact optimum of that shop,
so numbers from different shops are comparable and 0 means "as good as possible".
 
**Why the same seeds.** With the same seeds, Q-learning and the sweep face the same demand streams, so a
difference between them comes from the route, not from one route getting luckier days. The spread over
the ten seeds (sd, min, max) shows how far one run can be trusted.
 
## 4. The choice, and what would reverse it
 
**Recommendation: value iteration, for a manager who knows the shop's model**, that is the prices and
costs (which a manager always knows) and the demand distribution (which can be estimated from past
sales records). For this manager value iteration is best on every measure I took. On the fee shop it reaches
regret 0.0, while Q-learning has mean regret 31.8 (sd 31.2, worst seed 101.6) and the sweep 2,864.5. It does so with
**0 days** of experience, against 100,000 for Q-learning and 33,000 for the sweep, in about 0.03 s
of computing, against 4.64 s and 0.62 s. For a real shop a day of experience costs a real day, and for
Q-learning it also costs money, because one day in five is a random order. Value iteration needs no such days.
 
**For a manager who knows only the days that have passed** (no reliable demand model), I recommend
**Q-learning**, trained in a simulator built from those days if possible. On the fee shop it beat the
sweep at every budget I tried: at 1,000 days 408.8 vs 2,940.3, at 30,000 days 30.8 vs 2,864.5. Its
*worst* seed (1,098.2 at 1,000 days) was still better than the sweep's *best possible* answer (2,864.5).
The principle explains why. The sweep cannot express "wait, then batch", while Q-learning can.
 
**What would reverse the choice:**
- **No fee (K = 0).** Then the order-up-to sweep is enough. On the lecture shop it was optimal (regret 0.0
  on all 10 seeds) and simpler to explain to staff, and Q-learning was worse (39.2) after 100,000 days.
  The small fees in Part 4a (K = 50: regret 54.3) suggest the sweep stays acceptable while the fee is small.
- **The model is unknown or wrong.** If demand cannot be estimated, or changes over time, value iteration's
  "optimum" is for the wrong shop, and a route that learns from the real shop (Q-learning) should be used.
- **A very small budget of days.** I measured nothing below 1,000 days, where Q-learning's spread was already
  large (sd 404.4). A manager with only weeks of data should not trust a single Q-learning run.
- **A much larger shop** (many products, large capacity). Tables for both value iteration and Q-learning would
  become too large, and other methods (function approximation) would be needed.
 
## 5. What this comparison cannot settle
 
- **One shop, one demand distribution, two fees.** The full three-route comparison was run only at K = 0 and
  K = 400. At K = 100 or 200 the sweep's loss is smaller (352.1 and 983.3 in Part 4a), and I did not run Part 4c
  there. So I cannot say that Q-learning beats the sweep at small budgets for *every* fee. K = 400 is the case
  most favourable to Q-learning.
- **Ten seeds.** The Q-learning spread is large compared with some of the differences I see. Between 30,000
  and 100,000 days the mean regret changed from 30.8 to 31.8, much less than the sd (about 31–33). So I cannot
  claim that more days helped there. Between 3,000 and 10,000 days the mean *rose* from 110.4 to 144.2, also
  within the spread (sd 94.5 and 171.6), so it is noise, not a finding. On the lecture shop, Q-learning's regret
  of 39.2 is about one sd (41.5), so it is close to the optimum but not reliably at it.
- **Learner settings not varied.** I used the default α = 0.5, half-life 50 and ε = 0.2 and did not try others.
  A different ε or step-size schedule could change Q-learning's numbers, especially at small budgets.
- **The score ignores the cost of learning.** Regret is measured on the *final* greedy policy. The money lost
  during 100,000 days of exploration is not counted, and in a real shop it would be.
- **Value iteration's model is exact here by construction.** The lab never tests value iteration with a wrong
  model, so its advantage over the model-free routes is an upper bound.
 
**How certain is the ranking?** On the fee shop, value iteration > Q-learning > sweep is robust. The gap
to the sweep (≥ 2,864.5) is far larger than Q-learning's worst seed at any budget. The gap between value
iteration and Q-learning (31.8) is about one sd, so "Q-learning is close to optimal after 30,000 days" is
as strong as I can claim. **Next runs:** more seeds (e.g. 50), Part 4b/4c at K = 100 and 200, a few values of
ε and the half-life, and value iteration with a deliberately wrong demand distribution. Until then, the
recommendation in §4 holds for *this* shop with a known model and a large fee. The K = 0 case and the
small-budget case are where it is least certain.
 
## 6. AI-use declaration
 
I used **Claude** (Anthropic, via the claude.ai app) in this assignment for the following:
 
- **Understanding the task.** I asked it to explain what the lab requires, the three routes, regret and the
  grading scheme.
- **Code.** It suggested the code for the three functions I had to write (`bellman_backup`,
  `epsilon_greedy`, `q_update`). I pasted them into the notebook, ran every cell myself in Google Colab, and
  checked that `check_bellman_backup` and `check_q_learning` passed. I can explain each line. The backup
  averages the next-state value over the transition probabilities and adds the discounted result to the reward.
  ε-greedy picks a random legal order with probability ε. The update moves Q(s,a) a fraction α of the way
  towards r + γ·max Q(s',·).
- **Writing.** It drafted `DECOMPOSITION.md` and this document from my notebook's outputs. I read them,
  checked that every number appears in my notebook output and `results.json`, and edited the text.
- **Choices I made myself:** the fee K = 400 and running the notebook in Colab. All numbers come from my
  own run. No other AI tools were used.
 
