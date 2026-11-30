#!/usr/bin/env bash

set -euo pipefail


# install project with all dependencies
uv sync --all-groups --no-group cu12 --no-group cu13 --all-extras

# install the git hooks, and the environments of those that need one
uv run prek install --prepare-hooks
