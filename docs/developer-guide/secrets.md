# Scanning for secrets

Tokens, API keys and private keys must not be committed, in code, notebooks, `.env` files or
anywhere else. The Secure Development Policy names leaked partner and hardware tokens, such
as IBM Quantum tokens, as our biggest risk (see [the Secure Development Policy page on
Notion]). GitHub's own secret scanning isn't available for our private repositories, so the
project scans for secrets itself, with [gitleaks]:

| Where | What scans | What it covers |
|---|---|---|
| Your machine, when you commit | the `gitleaks` hook of `prek.toml` | the changes you are committing |
| The `lint` check of a pull request | the step "Scan the commits for secrets" of `.github/workflows/lint.yml` | every commit of the pull request, or of the merge group |
| Both | the hooks `detect-private-key` and `detect-aws-credentials` | private keys, including cut-off ones; the AWS secrets of your `~/.aws` configuration |

`.gitleaks.toml` configures gitleaks: it keeps the default rules (many token formats, and
high-entropy values assigned to names like `token`, `secret` or `api_key`), changes the one
for those values so that it also reads notebooks (see [Notebooks](#notebooks)), and adds one
for IBM Quantum API keys and tokens. Both the hook and the check read it, and both use the
version in `prek.toml`: the check runs the gitleaks of the hook, with `prek exec`.

## Notebooks

A notebook is JSON, and a code cell holds its lines as JSON strings, so the quotes around a
value are escaped: `"api_key = \"…\"\n"`. The default rule for generic secrets
(`generic-api-key`) doesn't accept the backslash, and misses `api_key = "…"` in a notebook
although it finds the same line in a `.py` file ([gitleaks#914]). `.gitleaks.toml` has the same
rule with a regex that accepts it: it keeps the keywords, the entropy and the stopwords of the
default rule, and applies to every file, so a secret is reported once, under the rule
`generic-api-key`, wherever it is. A notebook with such a value in a cell is stopped by the
hook and by the check, as a `.py` file is.

The hook and the check read the lines that a commit adds, so a value that is in a notebook
already is found when a commit or a pull request next changes that line. Treat it as any
other finding (see below): revoke the secret if it is one, or silence the line if it isn't.

`prek run --all-files` doesn't scan the files of the repository: the hook looks at what is
staged, so it finds nothing when you run it by hand. The check of the pull request is the one
that reads the commits.

gitleaks is built from source when the hook is first used, which takes about a minute (prek
downloads the Go toolchain if you don't have it): `uv run prek install --prepare-hooks` does
it at setup. Later runs take a fraction of a second.

## When it finds a secret

The output of gitleaks shows the rule, the file and the line, with the secret redacted
(`--redact`: it doesn't write secrets into logs).

1. **Revoke the secret first**, even if it never left your machine and nobody else has seen
   it, and create a new one. Do it before anything else: this is "If a secret leaks" of the
   Secure Development Policy, which also says whom to tell when it did leave. Removing a
   secret from the repository doesn't make it safe again.
2. **Take it out of the code.** Read it from the environment or from a secret manager
   (`os.environ["QISKIT_IBM_TOKEN"]`; for IBM Quantum, `QiskitRuntimeService()` reads the
   account that `save_account` stored in `~/.qiskit`, outside the repository), and keep
   `.env` files out of git (`.gitignore` has `.env`). In a notebook, don't paste the token in
   a cell.
3. **Remove it from the commits, if they aren't pushed.** The hook stops the commit, so
   nothing is committed yet: unstage the file, fix it and commit again. If the check of a
   pull request finds it, the secret is in a commit of the branch, and fixing it in a new
   commit isn't enough: the check reads every commit. Rewrite the commits of the branch
   (`git rebase -i`, or squash them) and force-push the branch. The secret was already on
   GitHub, hence step 1.

## False positives

A finding that isn't a secret (a test value, a public key identifier) is silenced in the
repository, so that the whole team and the check of the pull request see the same thing.

- **On the line**, for a single value: add a comment with `gitleaks:allow`. It goes in the
  commit that adds the line, which is what the hook checks:

  ```python
  EXAMPLE_TOKEN = "not-a-real-token-but-looks-like-one"  # gitleaks:allow
  ```

  In a notebook, the comment goes in the code cell, on the same line.
- **In `.gitleaksignore`**, for a finding you can't annotate, or that is already in a commit
  that can't change (a secret you have revoked, in the history of the branch). One
  fingerprint per line, and `#` starts a comment. The output of gitleaks prints it
  (`Fingerprint:`) for each finding, as `<commit>:<file>:<rule>:<line>`. The commit changes
  when the branch is rewritten or squashed, and the hook, which runs before the commit exists,
  doesn't have one: write `<file>:<rule>:<line>`, which matches in every commit and in the
  hook, and breaks when the line moves.

  ```text
  # revoked on 2026-01-15, was a test account
  src/old_experiment.py:ibm-quantum-token:12
  ```

- **A path or a pattern**, for many findings (generated files, fixtures): add an
  [allowlist] to `.gitleaks.toml`.

Review these changes like code: someone is deciding that a value isn't a secret.

## What isn't caught

gitleaks matches patterns, so it misses values that have no recognizable shape: a short value
or a common word has low entropy, and a name that has nothing like `key`, `secret`, `token` or
`password` in it doesn't trigger the generic rule. Notebooks add a gap: the default rules
that read the code around a value (a name, then `=`, then the quoted value) can miss it
there, as `generic-api-key` did, because the quotes are escaped. `.gitleaks.toml` fixes the
generic rule and the IBM Quantum rule only. Keep the credentials out of notebooks entirely,
and read the output of the scan, rather than only its exit code.

## Scanning the whole history once

The hook and the check look at new commits. When you adopt this in an existing repository
(and before moving up a maturity level, which the Secure Development Policy asks for), scan
all the history once. With the environment of the hook:

```bash
uv run prek exec gitleaks -- gitleaks git --redact --verbose .
```

or with a gitleaks of your own: `gitleaks git --redact --verbose .` (for example after
`brew install gitleaks`), or `nix run nixpkgs#gitleaks -- git --redact --verbose .`. Fix the
findings by revoking the secret first, as above. Rewriting the history is a last resort: it
breaks every other clone.

## Keeping the notebook rule up to date

The rule `generic-api-key` of `.gitleaks.toml` is a copy of the regex of the default rule
of the gitleaks version in `prek.toml`, with three changes that accept a backslash before a
quote (the comment above the rule lists them). The rest of the default rule (keywords,
entropy, stopwords, allowlists) comes from gitleaks, so it follows the version by itself, but
the regex doesn't. When the `gitleaks` hook moves (the pull request of the `update-tools`
workflow says so), compare the regex in `config/gitleaks.toml` at the new tag with the one in
`.gitleaks.toml`, carry over what changed, and update the version named in the comment. Delete
the rule if gitleaks fixes [gitleaks#914].

[gitleaks]: https://github.com/gitleaks/gitleaks
[gitleaks#914]: https://github.com/gitleaks/gitleaks/issues/914
[allowlist]: https://github.com/gitleaks/gitleaks#configuration
[the Secure Development Policy page on Notion]: https://app.notion.com/p/3e9311f67e108116bf23c6b72ac2bb5c
