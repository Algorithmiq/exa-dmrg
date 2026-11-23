import { createMDX } from 'fumadocs-mdx/next';

const withMDX = createMDX();

// DOCS_BUILD_CPUS limits the build workers. Next.js starts one per core by
// default, each with its own heap, which is too much for a small machine.
const cpus = Number(process.env.DOCS_BUILD_CPUS) || undefined;

/** @type {import('next').NextConfig} */
const config = {
  output: 'export',
  reactStrictMode: true,
  images: { unoptimized: true },
  // Set NEXT_PUBLIC_BASE_PATH when the site is served below a path prefix.
  basePath: process.env.NEXT_PUBLIC_BASE_PATH || undefined,
  ...(cpus ? { experimental: { cpus } } : {}),
};

export default withMDX(config);
