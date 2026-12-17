import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const siteRoot = path.resolve(__dirname, '..');
const repoRoot = path.resolve(siteRoot, '..');
const outDir = path.join(siteRoot, '.generated');
const ghBlob = 'https://github.com/caca2331/finesub/blob/main';

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function copyDir(src, dst) {
  ensureDir(dst);
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const s = path.join(src, entry.name);
    const d = path.join(dst, entry.name);
    if (entry.isDirectory()) {
      copyDir(s, d);
    } else {
      fs.copyFileSync(s, d);
    }
  }
}

/**
 * Rewrite relative links in a markdown file whose original repo-relative path is `origRel`
 * into valid VitePress site routes or GitHub blob URLs.
 */
function rewriteLinks(markdown, origRel) {
  const origDir = path.posix.dirname(origRel.replace(/\\/g, '/'));
  // Protect fenced code blocks from link rewriting
  const parts = markdown.split(/(```[\s\S]*?```)/g);
  return parts
    .map((part, idx) => {
      if (idx % 2 === 1) return part;
      return part.replace(/(\]\()([^)\s]+)(\))/g, (full, prefix, rawTarget, suffix) => {
        if (
          rawTarget.startsWith('http://') ||
          rawTarget.startsWith('https://') ||
          rawTarget.startsWith('mailto:') ||
          rawTarget.startsWith('#') ||
          rawTarget.startsWith('/')
        ) {
          return full;
        }
        const [relPath, hash = ''] = rawTarget.split('#');
        const frag = hash ? `#${hash}` : '';
        const repoPosix = path.posix.normalize(path.posix.join(origDir, relPath));

        // Images under docs/manual/assets/
        if (repoPosix.startsWith('docs/manual/assets/')) {
          const assetName = repoPosix.slice('docs/manual/assets/'.length);
          return `${prefix}/assets/${assetName}${suffix}`;
        }
        // Interactive showcase HTML (bypass VitePress SPA router via target="_blank")
        if (repoPosix === 'examples/showcase/index.html') {
          return `${prefix}/showcase/index.html${suffix}{target="_blank" rel="noopener"}`;
        }
        // Manual index
        if (repoPosix === 'docs/manual/index.md') {
          return `${prefix}/manual${frag}${suffix}`;
        }
        // Manual quickstart / guide pages
        if (repoPosix.startsWith('docs/manual/quickstart/') && repoPosix.endsWith('.md')) {
          const sub = repoPosix.slice('docs/manual/'.length).replace(/\/index\.md$/, '/').replace(/\.md$/, '');
          return `${prefix}/${sub}${frag}${suffix}`;
        }
        if (repoPosix.startsWith('docs/manual/guide/') && repoPosix.endsWith('.md')) {
          const sub = repoPosix.slice('docs/manual/'.length).replace(/\.md$/, '');
          return `${prefix}/${sub}${frag}${suffix}`;
        }
        if (repoPosix.startsWith('docs/manual/reference/') && repoPosix.endsWith('.md')) {
          const sub = repoPosix.slice('docs/manual/'.length).replace(/\/index\.md$/, '/').replace(/\.md$/, '');
          return `${prefix}/${sub}${frag}${suffix}`;
        }
        // Examples markdown pages
        if (repoPosix.startsWith('examples/') && repoPosix.endsWith('.md')) {
          const sub = repoPosix.replace(/\/README\.md$/i, '/').replace(/\.md$/, '');
          return `${prefix}/${sub}${frag}${suffix}`;
        }
        // Changelog
        if (repoPosix === 'CHANGELOG.md') {
          return `${prefix}/changelog${frag}${suffix}`;
        }
        // Anything else (developer docs, sample SRT/CSV/XML/TOML/Python files, LICENSE, etc.) -> GitHub blob
        return `${prefix}${ghBlob}/${repoPosix}${frag}${suffix}`;
      });
    })
    .join('');
}

function writeMarkdown(origRel, destRel) {
  const src = path.join(repoRoot, origRel);
  const dst = path.join(outDir, destRel);
  ensureDir(path.dirname(dst));
  const raw = fs.readFileSync(src, 'utf-8');
  fs.writeFileSync(dst, rewriteLinks(raw, origRel), 'utf-8');
}

function syncMarkdownTree(srcRelDir, dstRelDir, mapReadmeToIndex = false) {
  const absSrc = path.join(repoRoot, srcRelDir);
  for (const entry of fs.readdirSync(absSrc, { withFileTypes: true })) {
    if (entry.name === '__pycache__' || entry.name === 'showcase') continue;
    const childSrcRel = path.posix.join(srcRelDir, entry.name);
    if (entry.isDirectory()) {
      syncMarkdownTree(childSrcRel, path.posix.join(dstRelDir, entry.name), mapReadmeToIndex);
    } else if (entry.name.endsWith('.md')) {
      const targetName = mapReadmeToIndex && entry.name.toLowerCase() === 'readme.md' ? 'index.md' : entry.name;
      writeMarkdown(childSrcRel, path.posix.join(dstRelDir, targetName));
    }
  }
}

// Clean & rebuild .generated
fs.rmSync(outDir, { recursive: true, force: true });
ensureDir(outDir);

// 1. Home page
fs.copyFileSync(path.join(siteRoot, 'home.md'), path.join(outDir, 'index.md'));

// 2. Manual index + quickstart + guide + reference
writeMarkdown('docs/manual/index.md', 'manual.md');
syncMarkdownTree('docs/manual/quickstart', 'quickstart');
syncMarkdownTree('docs/manual/guide', 'guide');
syncMarkdownTree('docs/manual/reference', 'reference');

// 3. Static assets & showcase HTML into VitePress public/
copyDir(path.join(repoRoot, 'docs/manual/assets'), path.join(outDir, 'public/assets'));
ensureDir(path.join(outDir, 'public/showcase'));
fs.copyFileSync(
  path.join(repoRoot, 'examples/showcase/index.html'),
  path.join(outDir, 'public/showcase/index.html')
);

// 4. Examples markdown
syncMarkdownTree('examples', 'examples', true);

// 5. Changelog
writeMarkdown('CHANGELOG.md', 'changelog.md');

console.log('Synced docs into docs-site/.generated');
