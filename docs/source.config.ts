import { defineConfig, defineDocs } from 'fumadocs-mdx/config';
import { metaSchema, pageSchema } from 'fumadocs-core/source/schema';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import rehypeCitation from 'rehype-citation';
import remarkNumbering from './scripts/remark-numbering.mjs';
import rehypeBibLinks from './scripts/rehype-bib-links.mjs';

// You can customize Zod schemas for frontmatter and `meta.json` here
// see https://fumadocs.dev/docs/mdx/collections
export const docs = defineDocs({
  dir: 'content/docs',
  docs: {
    schema: pageSchema,
    postprocess: {
      includeProcessedMarkdown: true,
    },
  },
  meta: {
    schema: metaSchema,
  },
});

export default defineConfig({
  mdxOptions: {
    // The figures are plain files under `public/`: keep them as `<img src>`
    // instead of turning images into static imports.
    remarkImageOptions: { useImport: false },
    // `remarkNumbering` numbers the labelled equations and figures of a page
    // and resolves `@eq-…`, `@fig-…` and `@sec-…`. It needs the math nodes
    // of `remarkMath`.
    remarkPlugins: [remarkMath, remarkNumbering],
    // `rehypeCitation` resolves `[@key]` against bibliography.bib and
    // `rehypeBibLinks` points the citations at the references page.
    // `rehypeKatex` renders the math nodes. All run before the default
    // fumadocs plugins.
    rehypePlugins: (plugins) => [
      rehypeKatex,
      [
        rehypeCitation,
        {
          bibliography: './bibliography.bib',
          linkCitations: true,
          // The formatted bibliography is the references page.
          suppressBibliography: true,
        },
      ],
      rehypeBibLinks,
      ...plugins,
    ],
  },
});
