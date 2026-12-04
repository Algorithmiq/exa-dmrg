<!-- The title becomes the changelog entry, so write it for users:
     `<type>(<optional scope>): <description>`, with `!` after the type for a breaking change
     (see https://docs.exa-dmrg.algorithmiq.tech/developer-guide/commits-and-labels).
     Use "Closes #<issue>" to close the related issue when this PR is merged. -->

## Summary

<!-- What does this PR do, and why? -->

<!-- Keep this section above the Checklist: the changelog takes everything up to the next heading. -->
## Migration
<!-- Required for breaking changes (!) and deprecations. For any other change, only if users
     must act on it. Delete otherwise.
     The changelog shows it under the entry.
     What do users need to change? Show a before/after example if possible. -->

## Checklist

- [ ] Tests added or updated to cover the changes
- [ ] Documentation updated (docstrings, `docs/`, `README.md`) if needed
- [ ] `just lint` passes
- [ ] Engine change (`cpp/`, CMake files): the summary of a full test run on a production GPU (commit, GPU, passed and failed) is in a comment
- [ ] Bug fix for the current release: add the `backport` label (or ask a maintainer to)

## AI/LLM disclosure

- [ ] I did not use LLM tooling, or used it only privately for ideation
- [ ] I used the following tool to help write this PR description:
- [ ] I used the following tool to generate or modify code:

<!-- Any code generated or substantially modified by an LLM must be noted inline too. -->

> [!IMPORTANT]
> By opening this PR I confirm that I have read [CONTRIBUTING.md](https://github.com/Algorithmiq/exa-dmrg/blob/main/CONTRIBUTING.md) and I agree to the terms of the [Contributor License Agreement](https://github.com/Algorithmiq/exa-dmrg/blob/main/CLA.md).

> [!WARNING]
> If you're contributing on behalf of your employer, contact [cla@algorithmiq.fi](mailto:cla@algorithmiq.fi) to arrange a Corporate CLA.
