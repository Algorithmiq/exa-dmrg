// Writes content/docs/references.mdx from bibliography.bib: one entry per
// reference with the anchor `bib-<key>` that the citations in the text link to.
// Run by `npm run gen-references` and before every build.
import * as fs from 'node:fs';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const BIB = path.resolve(here, '../bibliography.bib');
const OUT = path.resolve(here, '../content/docs/references.mdx');

// The value that starts at `i` (after `=`): {braced}, "quoted" or a bare word.
function readValue(text, i) {
  while (/\s/.test(text[i])) i += 1;
  if (text[i] === '{' || text[i] === '"') {
    const close = text[i] === '{' ? '}' : '"';
    let depth = 0;
    let j = i;
    for (; j < text.length; j += 1) {
      if (text[j] === '{') depth += 1;
      else if (text[j] === '}') depth -= 1;
      if (j > i && text[j] === close && depth === (close === '}' ? 0 : 0)) break;
    }
    return [text.slice(i + 1, j), j + 1];
  }
  let j = i;
  while (j < text.length && !/[,\s}]/.test(text[j])) j += 1;
  return [text.slice(i, j), j];
}

function parse(text) {
  const entries = [];
  const head = /@(\w+)\s*\{\s*([^,\s]+)\s*,/g;
  for (let m = head.exec(text); m; m = head.exec(text)) {
    const entry = { type: m[1].toLowerCase(), key: m[2], fields: {} };
    let i = head.lastIndex;
    for (;;) {
      const f = /\s*(\w+)\s*=/y;
      f.lastIndex = i;
      const fm = f.exec(text);
      if (!fm) break;
      const [value, next] = readValue(text, f.lastIndex);
      entry.fields[fm[1].toLowerCase()] = value.replace(/\s+/g, ' ').trim();
      i = next;
      while (/[\s,]/.test(text[i])) i += 1;
    }
    entries.push(entry);
    head.lastIndex = i;
  }
  return entries;
}

// LaTeX markup of the titles and names, as far as the file uses it.
function clean(s) {
  return s
    .replace(/\\"\{?([aouAOU])\}?/g, (_, c) => ({ a: 'ä', o: 'ö', u: 'ü', A: 'Ä', O: 'Ö', U: 'Ü' })[c])
    .replace(/\\'\{?([aeiouAEIOU])\}?/g, (_, c) => c.normalize('NFD') + '́')
    .replace(/\\&/g, '&')
    .replace(/--/g, '–')
    .replace(/[{}]/g, '')
    .normalize('NFC');
}

function escapeMdx(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/\{/g, '&#123;').replace(/\}/g, '&#125;');
}

function authors(field) {
  const names = field.split(/\s+and\s+/).map((n) => {
    const [last, first] = n.split(/\s*,\s*/);
    if (!first) return clean(last);
    const initials = first
      .split(/[\s-]+/)
      .filter(Boolean)
      .map((p) => `${clean(p)[0]}.`)
      .join(' ');
    return `${initials} ${clean(last)}`;
  });
  if (names.length <= 2) return names.join(' and ');
  return `${names.slice(0, -1).join(', ')}, and ${names.at(-1)}`;
}

function link(f) {
  if (f.doi) return ` <a href="https://doi.org/${f.doi}">doi:${escapeMdx(f.doi)}</a>`;
  const arxiv = /arXiv:\s*([\w./-]+)/.exec(f.note ?? '');
  if (arxiv) return ` <a href="https://arxiv.org/abs/${arxiv[1]}">arXiv:${arxiv[1]}</a>`;
  if (f.url) return ` <a href="${f.url}">${escapeMdx(f.url)}</a>`;
  return '';
}

function format(e) {
  const f = e.fields;
  const parts = [];
  if (f.author) parts.push(`${escapeMdx(authors(f.author))},`);
  if (f.title) parts.push(`“${escapeMdx(clean(f.title))},”`);
  const venue = f.journal ?? f.booktitle;
  if (venue) {
    let v = `<em>${escapeMdx(clean(venue))}</em>`;
    if (f.volume) v += ` <strong>${escapeMdx(f.volume)}</strong>`;
    if (f.pages) v += `, ${escapeMdx(clean(f.pages))}`;
    parts.push(v);
  }
  if (f.publisher) parts.push(`${escapeMdx(clean(f.publisher))},`);
  if (f.year) parts.push(`(${f.year}).`);
  return `  <li id="bib-${e.key.toLowerCase()}">\n    ${parts.join(' ')}${link(f)}\n  </li>`;
}

const entries = parse(fs.readFileSync(BIB, 'utf8')).sort((a, b) =>
  (a.fields.author ?? '').localeCompare(b.fields.author ?? ''),
);

const page = `---
title: References
description: The literature the documentation cites.
---

{/* Generated from bibliography.bib by scripts/gen-references.mjs. Do not edit. */}

The papers and reviews cited in this documentation, in alphabetical order of the first author.

<ol>
${entries.map(format).join('\n')}
</ol>
`;

fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, page);
console.log(`gen-references: ${entries.length} entries -> ${path.relative(process.cwd(), OUT)}`);
