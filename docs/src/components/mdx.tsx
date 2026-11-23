import defaultMdxComponents from 'fumadocs-ui/mdx';
import { Figure, Caption } from '@/components/figure';
import { Equation } from '@/components/equation';
import { basePath } from '@/lib/shared';
import type { MDXComponents } from 'mdx/types';
import type { ImgHTMLAttributes } from 'react';

// The figures are SVG files under `public/` with no intrinsic dimensions.
// fumadocs' default `img` wraps Next.js' `Image`, which needs width and height,
// so those render as a plain `<img>`. A plain `<img>` does not get the site's
// path prefix from Next.js, so it is added here.
function Img({ src, ...props }: ImgHTMLAttributes<HTMLImageElement>) {
  const DefaultImg = defaultMdxComponents.img!;
  if (props.width == null && props.height == null) {
    const url = typeof src === 'string' && src.startsWith('/') ? `${basePath}${src}` : src;
    // eslint-disable-next-line @next/next/no-img-element
    return <img src={url} {...props} />;
  }
  return <DefaultImg src={src} {...props} />;
}

export function getMDXComponents(components?: MDXComponents) {
  return {
    ...defaultMdxComponents,
    Figure,
    Caption,
    Equation,
    img: Img,
    ...components,
  } satisfies MDXComponents;
}

export const useMDXComponents = getMDXComponents;

declare global {
  type MDXProvidedComponents = ReturnType<typeof getMDXComponents>;
}
