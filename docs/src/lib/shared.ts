export const appName = 'gpu-dmrg';
export const docsRoute = '/';
export const docsImageRoute = '/og/docs';
export const docsContentRoute = '/llms.mdx/docs';

// Path prefix of the deployed site ('' when it is served from the root of its host).
export const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? '';

export const gitConfig = {
  user: 'Algorithmiq',
  repo: 'gpu-dmrg',
  branch: 'main',
};
