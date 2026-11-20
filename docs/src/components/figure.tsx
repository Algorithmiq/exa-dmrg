// Fumadocs ships no figure/caption pair. `Figure` wraps an image and its
// `Caption` in a real `<figure>`/`<figcaption>`. A figure with an `id` is
// numbered by the build (scripts/remark-numbering.mjs) and can be referenced
// in the text as `@fig-…`.

import type { ReactNode } from 'react';

export function Figure({ id, children }: { id?: string; children?: ReactNode }) {
  // Markdown wraps a lone image in a `<p>`, and prose typography puts its own
  // margin on both: `mb-0` on the `<p>` and `my-0` on the `<img>`.
  return (
    <figure id={id} className="my-6 scroll-mt-24 [&>p]:mb-0 [&_img]:my-0 [&_img]:mx-auto">
      {children}
    </figure>
  );
}

export function Caption({ children }: { children?: ReactNode }) {
  return (
    <figcaption className="text-fd-muted-foreground text-sm mt-4 prose-no-margin">
      {children}
    </figcaption>
  );
}
