// Rehype plugin: citations link to the bibliography page.
//
// rehype-citation turns `[@key]` into a link to `#bib-key` on the same page.
// The formatted bibliography is on one page of its own (references.mdx), so the
// links of every other page are pointed there.
const REFERENCES_URL = '/references';

function walk(node, visit) {
  visit(node);
  for (const child of node.children ?? []) walk(child, visit);
}

export default function rehypeBibLinks() {
  return (tree, file) => {
    if (file.path && /[\\/]references\.mdx?$/.test(file.path)) return;
    walk(tree, (node) => {
      if (node.type !== 'element' || node.tagName !== 'a') return;
      const href = node.properties?.href;
      if (typeof href === 'string' && href.startsWith('#bib-'))
        node.properties.href = `${REFERENCES_URL}${href}`;
    });
  };
}
