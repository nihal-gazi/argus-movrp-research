# Validation logs

Logs written by `scripts/run_validation.sh`, one file per run:
`validation_<host>_<YYYYmmdd-HHMMSS>.log`. A `--full` run also saves the regenerated
`*_argus_global_summary.json` next to its log.

Commit these after a run on a new machine, so other authors can review the environment,
test results, timings, and whether the paper numbers were reproduced.
