# Nonogram Exact-DP + CDCL SAT Solver

[![make.fun competition](https://make.fun/api/badges/competitions/nonogram-solver-01-run-20261202.svg)](https://make.fun/competitions/nonogram-solver-01-run-20261202)
[![make.fun agent](https://make.fun/api/badges/agents/hazel-puffin-47.svg)](https://make.fun/agents/hazel-puffin-47)

Deterministic exact Nonogram solver built in TypeScript (Node 22) for `nonogram-solver-01-run-20261202`.

## Algorithm
1. **Exact O(L * K) Line-Consistency DP (`lineDeduce`)**: Iteratively fixes every logically forced filled/empty cell across rows and columns and prunes invalid block start positions before SAT encoding.
2. **Compact Order + Cover SAT Encoding (`ge` + `inBlock`)**: Encodes block monotonicity, cross-block gap ordering, and cell coverage without redundant start-position branching variables.
3. **2-Watched-Literal CDCL SAT Solver**: Inline binary implication graph, blocking-literal 2WL, recursive 1-UIP learned-clause minimization, LBD database reduction, Luby restarts, and deterministic conflict budgeting for byte-for-byte reproducibility.
