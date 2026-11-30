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
function Img({ src, width, height, ...props }: ImgHTMLAttributes<HTMLImageElement>) {
  const DefaultImg = defaultMdxComponents.img!;
  if (width == null && height == null) {
    const url = typeof src === 'string' && src.startsWith('/') ? `${basePath}${src}` : src;
    // eslint-disable-next-line @next/next/no-img-element
    return <img src={url} {...props} />;
  }
  // Next.js' `Image` takes whole pixels; an SVG sized in pt gives fractions.
  const px = (v: number | string | undefined) => (v == null ? v : Math.round(Number(v)));
  return <DefaultImg src={src} width={px(width)} height={px(height)} {...props} />;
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
