# Support plan

`exa-dmrg` is user-facing software, so it has a support plan: who supports it,
how problems are found and handled, and how it ends. The SDLC asks for it (see [the SDLC
page on Notion]).

TODO: fill in each section below. Write facts only: leave a TODO where nothing is decided.

## Who supports it

The engineer or team that owns the software, the product owner, and where users and the
partner report problems. Issues are handled during business hours. Bug reports go to the
central backlog with a severity: Critical, High, or Medium and Low.

TODO

## Monitoring

What the partner platform offers (job logs, status pages), what is watched, and who owns
it. Where possible, alerts go to a Slack channel. The SDLC lists monitoring and alerts
for user-facing software as a gap: name the engineer who owns it.

TODO

## Incidents

A Critical issue (the software is down on a partner platform, wrong results reach users,
or data is exposed) interrupts the cycle and is fixed immediately: review and tests are
never skipped, and the product owner or the Head of Product & Technology approves the
release. Within a week, write a short review: what happened, why, and what stops it
recurring. Who tells the users and the partner.

TODO

## Keeping it working

Outside changes can break working software: new versions of key libraries (such as
Qiskit), partner platform updates, and changes to the quantum hardware. Which upcoming
versions the tests run against, who tracks the partner's announcements, and how often the
dependencies are updated (at least monthly; security fixes follow the deadlines of the
Secure Development Policy).

TODO

## Retirement

When the software is no longer needed: mark it deprecated with a clear end date, tell the
users and the partner in advance, stop releases and archive the repository. The end date
and who is told.

TODO


[the SDLC page on Notion]: https://app.notion.com/p/3e9311f67e108173a397fb25d887ff4f
