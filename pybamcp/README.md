# pybamcp

Minimal Python BAMCP for the 5x5 grid example.

## Usage

### ENV=1 (5x5 Grid)

```
python3 -m pybamcp.run --BAMCP --ENV mgrid --gamma 0.97 --seed 10 --MCTSEC 5 --K 500 --N 1 --T 100 --SAMPLER lfsd --f mgrid
```

- FACT=0 uses Flat Dirichlet (alpha=1/S)
- FACT=3 uses Sparse FDM with SFDMalpha/SFDMbeta
- Outputs go to pybamcp/out/<name>_pybamcp; also prints total reward and elapsed time per run

### ENV=2 (MiniGrid)

```
python3 -m pybamcp.run --BAMCP --ENV 2 --gamma 0.99 --seed 10 --MCTSEC 5 --K 5000 --N 1 --T 100 --f mgrid_ix0_2
```

- `MGRID_INDEX` selects which wall/hole hypothesis to load (from minigrid/ugrid_gen).
- `MGRID_ORIENTATION` chooses between horizontal or vertical walls; use multiple runs to sweep hypotheses.
- `MGRID_START_*` / `MGRID_GOAL_*` let you override the default (top-left to bottom-right) episode bounds.
- The environment exposes 8 actions (cardinal + diagonal) with negative step-cost rewards until the goal is reached.
