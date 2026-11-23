// Remark plugin: numbered equations and figures, and references to them.
//
// A labelled display equation is written as
//
//   <Equation id="eq-name">
//
//   $$
//   ...
//   $$
//
//   </Equation>
//
// The equations of a page are numbered in order. The number goes into the
// formula as a KaTeX `\tag`, and `@eq-name` in the text of the same page becomes
// a link "Eq. (n)". `<Figure id="fig-name">` is numbered the same way: its
// caption starts with "Figure n." and `@fig-name` becomes a link "Figure n". A
// heading with an id (`## Title [#sec-name]`) is referenced as `@sec-name`,
// which becomes a link with the heading's text.
//
// References to another page are ordinary links, `[chapter 10](/theory/10-memory#eq-name)`.
import * as path from 'node:path';

const REF_PATTERN = /@((?:eq|fig|sec)-[a-z0-9]+(?:-[a-z0-9]+)*)/g;
// Text inside these nodes is not searched for references.
const SKIP = new Set(['link', 'linkReference', 'inlineCode', 'code', 'math', 'inlineMath', 'heading']);

function attribute(node, name) {
  const a = (node.attributes ?? []).find((x) => x.type === 'mdxJsxAttribute' && x.name === name);
  return typeof a?.value === 'string' ? a.value : null;
}

function textOf(node) {
  if (node.type === 'text' || node.type === 'inlineCode') return node.value;
  if (node.type === 'inlineMath') return `$${node.value}$`;
  return (node.children ?? []).map(textOf).join('');
}

function walk(node, visit) {
  visit(node);
  for (const child of node.children ?? []) walk(child, visit);
}

function tagMath(node, number) {
  const math = (node.children ?? []).find((c) => c.type === 'math');
  if (!math) return false;
  math.value = `${math.value}\n\\tag{${number}}`;
  // remark-math keeps a copy of the formula for the conversion to HTML.
  const code = math.data?.hChildren?.[0]?.children?.[0];
  if (code?.type === 'text') code.value = math.value;
  return true;
}

function labelCaption(node, number) {
  const caption = (node.children ?? []).find(
    (c) => c.type === 'mdxJsxFlowElement' && c.name === 'Caption',
  );
  if (!caption) return;
  const label = [
    { type: 'strong', children: [{ type: 'text', value: `Figure ${number}.` }] },
    { type: 'text', value: ' ' },
  ];
  const first = caption.children?.[0];
  if (first?.type === 'paragraph') first.children.unshift(...label);
  else caption.children = [{ type: 'paragraph', children: label }, ...(caption.children ?? [])];
}

function headingId(node) {
  const fromData = node.data?.hProperties?.id;
  if (typeof fromData === 'string') return fromData;
  const m = /\[#([^\]]+)\]\s*$/.exec(textOf(node));
  return m ? m[1] : null;
}

// The title of a heading in quotation marks, as the text of a reference to it. The
// children are copied, so that a formula in the title is rendered in the reference too.
function headingLabel(node) {
  const children = structuredClone(node.children ?? []);
  const last = children[children.length - 1];
  if (last?.type === 'text') {
    last.value = last.value.replace(/\s*\[#[^\]]+\]\s*$/, '');
    if (!last.value) children.pop();
  }
  return [{ type: 'text', value: '“' }, ...children, { type: 'text', value: '”' }];
}

export default function remarkNumbering() {
  return (tree, file) => {
    const where = file.path ? path.relative(process.cwd(), file.path) : 'page';
    const labels = new Map();
    let equations = 0;
    let figures = 0;

    walk(tree, (node) => {
      if (node.type === 'mdxJsxFlowElement' && node.name === 'Equation') {
        const id = attribute(node, 'id');
        equations += 1;
        if (!tagMath(node, equations))
          console.warn(`remark-numbering: <Equation id="${id}"> without a display formula in ${where}`);
        if (id) labels.set(id, [{ type: 'text', value: `Eq. (${equations})` }]);
      } else if (node.type === 'mdxJsxFlowElement' && node.name === 'Figure') {
        const id = attribute(node, 'id');
        if (!id) return;
        figures += 1;
        labelCaption(node, figures);
        labels.set(id, [{ type: 'text', value: `Figure ${figures}` }]);
      } else if (node.type === 'heading') {
        const id = headingId(node);
        if (id) labels.set(id, headingLabel(node));
      }
    });

    const resolve = (node) => {
      if (SKIP.has(node.type) || !node.children) return;
      const out = [];
      for (const child of node.children) {
        if (child.type !== 'text') {
          resolve(child);
          out.push(child);
          continue;
        }
        let last = 0;
        for (const m of child.value.matchAll(REF_PATTERN)) {
          const target = labels.get(m[1]);
          if (!target) {
            console.warn(`remark-numbering: unresolved reference @${m[1]} in ${where}`);
            continue;
          }
          if (m.index > last) out.push({ type: 'text', value: child.value.slice(last, m.index) });
          out.push({ type: 'link', url: `#${m[1]}`, children: structuredClone(target) });
          last = m.index + m[0].length;
        }
        if (last === 0) out.push(child);
        else if (last < child.value.length) out.push({ type: 'text', value: child.value.slice(last) });
      }
      node.children = out;
    };
    resolve(tree);
  };
}
