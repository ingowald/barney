# Barney Documentation

A responsive documentation site for [NVIDIA Barney](https://github.com/NVIDIA/barney), an open-source ANARI renderer for scientific visualization. It uses React, Vite, and NVIDIA Kaizen UI’s `@nvidia/foundations-css` and `@nvidia/foundations-react-core` packages.

## Run locally

Use Node.js 22.12 or newer.

```sh
npm ci
npm run dev
```

`npm run build` produces the static site in `dist/`. Use `npm run preview` to check that build locally. The relative asset paths and hash-based navigation let the site run from a subdirectory on a static host without rewrite rules.

## Content and examples

- `src/content.js` holds route metadata, search entries, and backend recipes. `src/pages.jsx` renders the tutorials and references, and `src/technical.jsx` covers backends, geometry, volumes, frames, and parallel rendering.
- The guides clone the default branches of Barney and hayStack, including their submodules. The downloadable first-frame and structured-volume samples and the device probe were tested with ANARI SDK 0.17.1 and CPU/Embree.
- The homepage and gallery use renders from the [upstream Barney repository](https://github.com/NVIDIA/barney). Their upstream license is in `public/barney-source-license.txt`.
- The multi-GPU hayStack guide covers single-node GPU rendering, MPI, and a single-device smoke test, with a desktop viewer recipe. Its reference image was rendered through hayStack using Barney’s CPU backend.

## Checks

Run `npm test` for search, routing, and build recipe tests. To test the production site in Chromium, run `npm run build` and `npm run preview` in one terminal, then run:

```sh
npx playwright-core install chromium --only-shell
npm run test:browser
```

The browser tests can also use `CHROMIUM_EXECUTABLE` to point at a local Chromium binary or `SITE_URL` to point at a different preview.
