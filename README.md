# Adaptive Transformer for AST-v2 Deraining

This repository contains the auditable engineering code for an AST-v2 image-deraining
study. The project evaluates controlled architectural and channel-level interventions
under a reproducible data, checkpoint, and evaluation contract.

The repository is intentionally source-first. Dataset archives, model weights, training
runs, caches, logs, and generated figures remain outside Git and are not required for
the repository to be inspected.

## Research Scope

The codebase supports the following stages:

- a frozen AST-v2 baseline and smoke checks;
- diagnostic channel and layer interventions;
- RPSA-style attention experiments;
- RGB correction experiments;
- D3-AST execution helpers and controlled evaluation;
- manifest, provenance, checkpoint, and result-validation utilities.

The experiments distinguish engineering fixtures from complete benchmarks. Small public
fixtures are useful for checking data flow and parser behavior, but their metrics must
not be presented as full Rain200L or SPAD results.

## Repository Layout

```text
project/
  configs/       Versioned experiment configurations
  tests/         Unit and smoke tests
  *.py           Training, inference, evaluation, and audit entry points

../datasets/     Local datasets and small engineering fixtures
../manifests/    Data manifests and identity hashes
../checkpoints/  Local model weights and checkpoints
../runs/         Training, evaluation, and audit outputs
../envs/         Local Python environments
```

The directories above are deliberately outside the public repository. Rebind them with
command-line arguments or an equivalent local layout when working on another machine.

## Quick Validation

The commands below use the CPU environment that was used for the checked-in smoke
validation. A normal Python environment can be used when its dependencies satisfy the
repository requirements.

```bash
cd project
export CUDA_VISIBLE_DEVICES=''
PY=/path/to/python

"$PY" smoke_test_astv2.py
"$PY" -m unittest discover -s tests -v
python -m py_compile $(find . -type f -name '*.py' -not -path './.git/*')
```

The last recorded validation run passed 60 unit tests and compiled all Python modules.
These checks validate software contracts; they do not reproduce a complete benchmark.

## Fixture Evaluation Example

The following example is intentionally limited to the small author-provided fixture.
It is an engineering check, not a development baseline or a claim of full-data
performance.

```bash
"$PY" verify_dataset.py \\
  --root ../datasets/Rain200L_author_train_fixture \\
  --source 'cschenxiang/NeRD-Rain pinned public training examples' \\
  --fixture-only \\
  --output ../manifests/rain200l_author_train_fixture

"$PY" infer.py \\
  --input ../datasets/Rain200L_author_train_fixture/train/input \\
  --weights ../checkpoints/official/rainStreak_ASTv2_hf_demo.pth \\
  --output ../runs/m2_real_fixture/predictions

"$PY" evaluate_derain.py \\
  --manifest ../manifests/rain200l_author_train_fixture/pairs.jsonl \\
  --root ../datasets/Rain200L_author_train_fixture \\
  --predictions ../runs/m2_real_fixture/predictions \\
  --split engineering_fixture \\
  --output ../runs/m2_real_fixture/evaluation
```

## Reproducibility and Limitations

- Publicly available weights and third-party sources are recorded with provenance and
  hashes where applicable; provenance does not imply official reproduction.
- Continuous model outputs should be preserved before PNG quantization when comparing
  MSE or other numerical metrics.
- MATLAB/Y8 cross-validation remains a separate validation requirement for the relevant
  protocol.
- Local absolute paths in historical state files describe the original execution
  environment. They are not public data dependencies.
- Results from fixtures, CPU smoke tests, or incomplete protocol branches must not be
  described as complete benchmark results.

## License and Attribution

Review the repository history and source headers for the attribution and license terms of
upstream implementations. This repository does not redistribute private datasets,
personal records, model weights, or generated experiment artifacts.
