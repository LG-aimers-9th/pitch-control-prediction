# V19 mixture-of-experts

V19 keeps the V14 CatBoost + five-NN ensemble and V18's time-OOF residual expert.
It adds a hierarchical platoon lookup trained only from the already-generated
2023/2024 OOF residuals:

1. pitcher × batter hand × game type
2. pitcher × base state × game type
3. pitcher team × batter hand × game type
4. hand × count × game type
5. league × count × batter hand

Each cell uses a strength-100 Bayesian shrinkage prior and is used only when its
sample count reaches 100. It is gated to regular-season rows through August.
The lookup is a residual, not a raw target encoding, avoiding the distribution
failure observed in the earlier target-encoding experiment. No test-row aggregate
or test target is read at inference.

The 2024 blind transfer audit improved the V14 CatBoost component by 25.18 points
with the V18 residual and a further approximately 7.65 points with the lookup
at its standalone optimum. The final V19 alpha is 0.15 to limit transfer risk.

## Actual leaderboard

- V19: **1026**
- Best confirmed submission7/V11: 995.070568569
- Improvement: approximately +30.93 points

The public result confirms that adding the time-OOF residual and hierarchical
lookup experts transferred to 2025 substantially better than the failed model
replacement experiments.
