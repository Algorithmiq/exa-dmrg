# Documentation site

The site is built with [Fumadocs](https://fumadocs.dev/) on Next.js and exported as static
files. CI (`.github/workflows/docpages.yml`) builds it on every push to `main` and deploys it to
the private GitHub Pages of the repository, at the custom domain
[docs.exa-dmrg.algorithmiq.tech](https://docs.exa-dmrg.algorithmiq.tech). A pull request that changes the docs builds them
without deploying.

```
docs/
  content/docs/      the pages (.mdx); meta.json files set the order of the navigation
  public/figures/    the figures (committed SVG files)
  figures/           the scripts that generate the figures (CI does not run them)
  bibliography.bib   the literature; references.mdx is generated from it
  scripts/           the build plugins and the preview server
  src/               the Next.js application (layout, components, styling)
```

`public/figures/fig-pr-lifecycle.svg` is an [Archify](https://github.com/tt-a1i/archify) workflow
diagram drawn from `figures/fig-pr-lifecycle.workflow.json`, exported by Archify 3.3.2 from `docs/`:

```bash
archify export-svg workflow figures/fig-pr-lifecycle.workflow.json public/figures/fig-pr-lifecycle.svg --theme light --quality showcase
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
host. CI takes it from the Pages configuration: with the custom domain, the site is served from
the root and the prefix is empty.

## Deployment

The custom domain is set in the repository settings (Pages > Custom domain), not in a `CNAME`
file: a site deployed by a workflow ignores the file. The README and `pyproject.toml`
(`Documentation`) link to it.
