# Setting up the Copilot coding agent

To enable the Copilot coding agent for `exa-dmrg`:

- Go to the [repository's settings](https://github.com/Algorithmiq/exa-dmrg/settings)
- Click on "Environments" on the left-hand vertical bar
- Click "New environment"
- Choose "copilot" as name

Coding agents, including the Copilot coding agent, read the instructions in
`AGENTS.md`, at the root of the repository. Describe your project there.

The workflow `.github/workflows/copilot-setup-steps.yml` sets up the agent's environment: uv,
just and the dependencies. `AGENTS.md` tells the agent to run the
recipes of the `justfile` (`just --list`) instead of the underlying commands.

If you need help, ask one of the software engineers.
