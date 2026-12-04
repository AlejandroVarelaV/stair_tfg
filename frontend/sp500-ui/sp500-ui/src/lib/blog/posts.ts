import fs from "fs";
import path from "path";
import matter from "gray-matter";
import { marked } from "marked";
import { locales, type Locale } from "@/i18n";

const BLOG_DIR = path.join(process.cwd(), "src", "content", "blog");

export interface BlogPostMeta {
  slug: string;
  locale: Locale;
  title: string;
  description: string;
  date: string;
}

export interface BlogPost extends BlogPostMeta {
  html: string;
}

// The slug comes from the filename (<slug>.<locale>.md), the only source of
// truth for URLs. A `slug:` field in the frontmatter is ignored on purpose:
// honouring it would advertise URLs that getPost() cannot resolve.
const FILENAME_RE = /^(.+)\.([a-z]{2})\.md$/;

/**
 * gray-matter parses an unquoted YAML date (e.g. `date: 2026-09-16`) into a
 * JS Date, not a string, even though frontmatter data is typed `any`. Force
 * it back to a YYYY-MM-DD string here so a bad/missing frontmatter date can
 * never reach a page as a raw object (React error #31) or crash rendering.
 */
function normalizeDate(value: unknown): string | null {
  if (value instanceof Date) {
    if (Number.isNaN(value.getTime())) return null;
    return value.toISOString().slice(0, 10);
  }
  if (typeof value === "string") {
    const trimmed = value.trim();
    return trimmed.length > 0 ? trimmed : null;
  }
  return null;
}

function listFiles(): string[] {
  try {
    return fs.readdirSync(BLOG_DIR).filter((f) => f.endsWith(".md"));
  } catch {
    return [];
  }
}

function readMeta(file: string): { slug: string; locale: string; data: Record<string, unknown> } | null {
  const match = file.match(FILENAME_RE);
  if (!match) return null;
  const [, slug, locale] = match;
  const raw = fs.readFileSync(path.join(BLOG_DIR, file), "utf-8");
  const { data } = matter(raw);
  return { slug, locale, data };
}

export function getPostsForLocale(locale: Locale): BlogPostMeta[] {
  const posts: BlogPostMeta[] = [];
  for (const file of listFiles()) {
    const parsed = readMeta(file);
    if (!parsed || parsed.locale !== locale) continue;
    const date = normalizeDate(parsed.data.date);
    if (!date) continue;
    posts.push({
      slug: parsed.slug,
      locale,
      title: parsed.data.title as string,
      description: parsed.data.description as string,
      date,
    });
  }
  return posts.sort((a, b) => (a.date < b.date ? 1 : a.date > b.date ? -1 : 0));
}

/** Every existing (locale, slug) pair on disk, for generateStaticParams and the sitemap. */
export function getAllPostParams(): { locale: Locale; slug: string }[] {
  const params: { locale: Locale; slug: string }[] = [];
  for (const file of listFiles()) {
    const parsed = readMeta(file);
    if (!parsed) continue;
    if (!locales.includes(parsed.locale as Locale)) continue;
    if (!normalizeDate(parsed.data.date)) continue;
    params.push({
      locale: parsed.locale as Locale,
      slug: parsed.slug,
    });
  }
  return params;
}

export function getPost(locale: Locale, slug: string): BlogPost | null {
  const filePath = path.join(BLOG_DIR, `${slug}.${locale}.md`);
  if (!fs.existsSync(filePath)) return null;
  const raw = fs.readFileSync(filePath, "utf-8");
  const { data, content } = matter(raw);
  const date = normalizeDate(data.date);
  if (!date) return null;
  const html = marked.parse(content) as string;
  return {
    slug,
    locale,
    title: data.title as string,
    description: data.description as string,
    date,
    html,
  };
}
