import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { getTranslations } from "next-intl/server";
import { SectionHeader } from "@/components/common/SectionHeader";
import { buildPageMetadata, SITE_URL } from "@/lib/seo/metadata";
import { getPost, getAllPostParams } from "@/lib/blog/posts";
import { locales, defaultLocale, type Locale } from "@/i18n";

export function generateStaticParams() {
  return getAllPostParams();
}

export async function generateMetadata({
  params,
}: {
  params: { locale: string; slug: string };
}): Promise<Metadata> {
  const locale = locales.includes(params.locale as Locale)
    ? (params.locale as Locale)
    : defaultLocale;
  const post = getPost(locale, params.slug);
  if (!post) return {};

  const availableLocales = getAllPostParams()
    .filter((p) => p.slug === post.slug)
    .map((p) => p.locale as Locale);

  return buildPageMetadata({
    locale,
    path: `/blog/${post.slug}`,
    title: post.title,
    description: post.description,
    availableLocales,
  });
}

export default async function BlogPostPage({
  params,
}: {
  params: { locale: string; slug: string };
}) {
  const locale = locales.includes(params.locale as Locale)
    ? (params.locale as Locale)
    : defaultLocale;
  const post = getPost(locale, params.slug);
  if (!post) notFound();

  const t = await getTranslations({ locale, namespace: "blog" });

  const jsonLd = {
    "@context": "https://schema.org",
    "@type": "BlogPosting",
    headline: post.title,
    description: post.description,
    datePublished: post.date,
    inLanguage: locale,
    author: {
      "@type": "Person",
      name: "Alejandro Varela",
    },
    url: `${SITE_URL}/${locale}/blog/${post.slug}`,
  };

  return (
    <main className="relative w-full min-h-screen">
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd) }}
      />
      <SectionHeader />
      <article className="max-w-3xl mx-auto px-6 py-16">
        <a
          href={`/${locale}/blog`}
          className="inline-block text-sm text-[var(--accent)] mb-8"
        >
          {t("backToList")}
        </a>
        <header className="space-y-2 mb-8">
          <h1 className="font-display text-2xl md:text-3xl font-bold text-[var(--text-primary)]">
            {post.title}
          </h1>
          <time
            dateTime={post.date}
            className="block text-xs text-[var(--text-muted)] opacity-75"
          >
            {post.date}
          </time>
        </header>
        <div
          className={[
            "article-content",
            "space-y-4 text-sm md:text-base leading-relaxed text-[var(--text-muted)]",
            "[&_h2]:font-display [&_h2]:text-lg [&_h2]:md:text-xl [&_h2]:font-bold [&_h2]:text-[var(--text-primary)] [&_h2]:pt-2",
            "[&_a]:text-[var(--accent)] [&_a]:underline [&_a]:underline-offset-2",
          ].join(" ")}
          dangerouslySetInnerHTML={{ __html: post.html }}
        />
      </article>
    </main>
  );
}
