import { build } from "esbuild";
import { compile } from "tailwindcss";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { lessons } from "./links.ts";
import { reading } from "./reading.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "../..");
const text = path => readFile(join(root, path), "utf8");
const assets = new Set(["/terrain.svg", "/fonts/geist-latin.woff2", "/fonts/geist-mono-latin.woff2"]);

// The site uses CSS Modules, local fonts and one Tailwind utility. Compile the
// reset and that utility without scanning the checkout or reading .next files.
async function globalStyles() {
  const template = await text("app/globals.css");
  const base = await readFile(fileURLToPath(import.meta.resolve("tailwindcss/index.css")), "utf8");
  const css = template.replace('@import "tailwindcss";', () => base);
  return (await compile(css, { base: root })).build(["sr-only"]);
}

const offlineStyles = {
  name: "offline-styles",
  setup(api) {
    api.onLoad({ filter: /[/\\]globals\.css$/ }, async () => ({
      contents: await globalStyles(), loader: "css", resolveDir: root,
    }));
    api.onResolve({ filter: /^\// }, async args => {
      if (args.kind !== "url-token") return;
      if (!assets.has(args.path)) throw new Error("Unexpected asset in offline CSS.");
      const type = args.path.endsWith(".svg") ? "image/svg+xml" : "font/woff2";
      const bytes = await readFile(join(root, "public", args.path));
      return { path: "data:" + type + ";base64," + bytes.toString("base64"), external: true };
    });
    // Next exposes a default style map. esbuild exposes the local class
    // names as individual exports. Adapt imports without editing site sources.
    api.onResolve({ filter: /\.module\.css$/, namespace: "file" }, args => {
      const path = args.path.startsWith("@/") ? join(root, args.path.slice(2))
        : resolve(args.resolveDir, args.path);
      return { path, namespace: "style-map" };
    });
    api.onLoad({ filter: /.*/, namespace: "style-map" }, args => ({
      contents: "import * as styles from " + JSON.stringify(args.path) + ";export default styles;",
      loader: "js", resolveDir: root,
    }));
  },
};

export async function buildIndex() {
  const result = await build({
    absWorkingDir: root,
    entryPoints: ["scripts/offline/index.tsx"],
    alias: {
      "@/lib/paper-download": join(here, "links.ts"),
      "@": root, "next/link": join(here, "navigation.tsx"),
      "next/navigation": join(here, "navigation.tsx"),
      "offline/jsx-runtime": join(here, "jsx.mjs"),
    },
    bundle: true, write: false, outdir: "build", minify: true,
    legalComments: "inline", charset: "utf8", platform: "browser",
    jsx: "automatic", jsxImportSource: "offline",
    loader: { ".module.css": "local-css" },
    plugins: [offlineStyles],
    define: {
      "process.env.NODE_ENV": '"production"',
      "process.env.NEXT_PUBLIC_GUIDE_URL": '""',
    },
  });
  if (result.outputFiles.length !== 2 || result.warnings.length) {
    throw new Error("Expected one script and one stylesheet with no warnings.");
  }
  const js = result.outputFiles.find(f => f.path.endsWith(".js")).text
    .replace(/<\/script/gi, "<\\/script");
  const css = result.outputFiles.find(f => f.path.endsWith(".css")).text;
  const digest = createHash("sha256").update(js).digest("base64");
  if (/<\/style|url\((?!["']?data:)/i.test(css) || js.includes(root) ||
      /api\.github\.com|NEXT_PUBLIC_|_vercel\/|\/Users\/|\/private\/tmp\//.test(js)) {
    throw new Error("Unexpected asset, service or build path. Check " +
      (css.match(/<\/style|url\((?!["']?data:)/i)?.[0] ??
       js.match(/api\.github\.com|NEXT_PUBLIC_|_vercel\/|\/Users\/|\/private\/tmp\//)?.[0] ?? "the script"));
  }
  return [
    '<!doctype html><html lang="en"><head><meta charset="utf-8">',
    '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; base-uri \'none\'; ' +
      "form-action 'none'; connect-src 'none'; font-src data:; img-src data:; " +
      "style-src 'unsafe-inline'; script-src 'sha256-" + digest + "'\">",
    '<meta name="viewport" content="width=device-width, initial-scale=1">',
    '<meta name="referrer" content="no-referrer"><title>KalshiBot · Offline</title>',
    "<style>" + css + "</style></head><body>",
    '<div id="app"><noscript>' + reading() + '</noscript></div>',
    "<script>" + js + "</script></body></html>\n",
  ].join("");
}

// The Python packer receives these exact files over a pipe. Nothing else in
// public, the working tree, the environment or previous builds is collected.
if (resolve(process.argv[1] ?? "") === fileURLToPath(import.meta.url)) {
  process.stdout.write(JSON.stringify({ html: await buildIndex(), lessons }));
}
