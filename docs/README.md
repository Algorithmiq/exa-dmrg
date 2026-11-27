# Documentation site

The site is built with [Fumadocs](https://fumadocs.dev/) on Next.js and exported as static
files. CI (`.github/workflows/docpages.yml`) builds it on every push to `main` and deploys it to
Cloudflare Pages, as monoprop does. A pull request that changes the docs gets a preview of its
own, whose address the workflow comments on the pull request.

```
docs/
  content/docs/      the pages (.mdx); meta.json files set the order of the navigation
  public/figures/    the figures (committed SVG files)
  figures/           the scripts that generate the figures (CI does not run them)
  bibliography.bib   the literature; references.mdx is generated from it
  scripts/           the build plugins and the preview server
  src/               the Next.js application (layout, components, styling)
```

## Writing a page

A page starts with a front matter block with `title` and `description`. Besides Markdown the
pages use:

- **Math:** `$…$` inline and `$$…$$` on lines of their own, rendered by KaTeX.
- **Numbered equations:** wrap the display formula in `<Equation id="eq-name">`, with a blank
  line after the opening and before the closing tag. The build numbers the equations of a
  page, and `@eq-name` in the text of the same page becomes a link "Eq. (n)". Refer to an
  equation of another page with an ordinary link, `[chapter 10](/theory/10-memory#eq-name)`.
- **Sections:** give a heading an id with `## Title [#sec-name]` and refer to it with
  `@sec-name` on the same page or with a link from another one.
- **Figures:** `<Figure id="fig-name">` around the image and a `<Caption>`. Figures with an id
  are numbered and referenced as `@fig-name`.
- **Code boxes:** `<Callout title="In the code">` names the functions that implement what
  the text above derives. `type="warn"` and `type="error"` give the warning styles.
- **Citations:** `[@key]` for an entry of `bibliography.bib`. The citation links to the
  references page.

In MDX the characters `{`, `}` and `<` are syntax. Outside formulas and code they are written
`\{`, `\}` and `\<`. A line inside a paragraph must not start with `- `, `+ ` or a number
followed by a period, because Markdown reads that as the start of a list, also in the
middle of a formula.

The theory chapters follow one pattern: a concept is derived first, with its equation, and a
code box then names the function and the file that implement it. Each chapter ends with a
code map. No part of the engine should be without a reference in a chapter.

## Building

```bash
cd docs
npm ci          # install the pinned dependencies
npm run build   # static export in docs/out
python3 scripts/serve.py   # preview on http://localhost:8123
```

`npm run dev` starts a server that reloads on changes.

The build starts one worker per core, each with its own heap. On a machine with little
memory limit it:

```bash
DOCS_BUILD_CPUS=1 NODE_OPTIONS=--max-old-space-size=1400 npm run build
```

`NEXT_PUBLIC_BASE_PATH` sets the path prefix when the site is not served from the root of its
host. Cloudflare serves it from the root: CI doesn't set it.

## Deployment

The site is the Cloudflare Pages project `exa-dmrg-docs`, deployed with wrangler: the branch
`main` is production, a pull request is the preview `pr-<number>`. Setting it up, once:

1. In the Cloudflare account of Algorithmiq, create the project as a Direct Upload project
   (Workers & Pages > Create > Pages > Upload assets), named `exa-dmrg-docs` with the production
   branch `main`, or deploy a local build once:
   `npx wrangler pages deploy docs/out --project-name=exa-dmrg-docs --branch=main`.
2. Add the repository secrets `CLOUDFLARE_API_TOKEN`, a token with the permission
   Account > Cloudflare Pages > Edit, and `CLOUDFLARE_ACCOUNT_ID`.
3. Add the custom domain `docs.exa-dmrg.algorithmiq.tech` to the project (Custom domains);
   the README and `pyproject.toml` (`Documentation`) link to it.

The project has the name the repository takes in the rename to exa-dmrg (#95): a Cloudflare Pages
project can't be renamed.

A pull request from a fork gets no secrets: its docs are built but not deployed.
