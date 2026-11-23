// A display equation with a label. The build numbers the equations of a page
// in order (scripts/remark-numbering.mjs writes the number into the formula as
// a KaTeX `\tag`), and `@eq-…` in the text becomes a link to this element.

import type { ReactNode } from 'react';

export function Equation({ id, children }: { id: string; children?: ReactNode }) {
  return (
    <div id={id} className="scroll-mt-24 overflow-x-auto">
      {children}
    </div>
  );
}
