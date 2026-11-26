<!-- The title becomes the changelog entry, so write it for users:
     `<type>(<optional scope>): <description>`, with `!` after the type for a breaking change
     (see docs/developer-guide/commits-and-labels.md).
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
- [ ] `just lint` passes
- [ ] Bug fix for the current release: add the `backport` label (or ask a maintainer to)
