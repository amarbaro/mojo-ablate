# Rules

- check_tpe.sh ran a stale .work/tpe from an older source -> every gate builds the binary it tests, in the gate.
- TPE lost to random on the 4D bowl in Mojo and in a Python replica (1.15 vs 0.41) while Optuna 5.0 won (0.11 vs 0.52) -> port the reference implementation from its source, never from memory of the paper.
