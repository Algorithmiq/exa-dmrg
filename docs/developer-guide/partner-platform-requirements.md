# Partner platform requirements

`exa-dmrg` is user-facing software: users run it on a partner's cloud platform.
This page records what the platform asks of it and how the project meets that. The SDLC
asks every user-facing project for it (see [the SDLC page on Notion]); the product owner
manages the relationship with the partner.

TODO: fill in each section below. Write facts only: leave a TODO where nothing is decided.

## Partner platform

Which platform or platforms the software runs on, who the contact at the partner is, and
where the partner documents its requirements.

TODO

## Submission and review

The partner's submission and review process, how long it takes, and how the release date
is agreed in advance.

TODO

## Security and other requirements

What security, packaging, runtime and resource requirements the partner sets, and how the
project meets each of them.

TODO

## Environments and credentials

The partner's staging environment, if there is one, and how to use it. Who holds the
credentials for the staging and production environments (named engineers only), and where
they are stored (GitHub secrets or the password manager, never in code, notebooks or
Slack). Development and test use different credentials from production.

TODO

## Releasing

Before a release: the check in the partner's staging environment (where one exists), and
the rollback plan for each platform (usually redeploying the previous version). After a
release: the quick check on the live platform, and how the release notes reach the users
and the partner.

TODO


[the SDLC page on Notion]: https://app.notion.com/p/3e9311f67e108173a397fb25d887ff4f
