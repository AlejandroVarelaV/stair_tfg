import type { Metadata } from "next";
import Link from "next/link";
import { getTranslations } from "next-intl/server";
import { SectionHeader } from "@/components/common/SectionHeader";
import { Card } from "@/components/common/Card";
import { buildPageMetadata } from "@/lib/seo/metadata";
import { getPostsForLocale } from "@/lib/blog/posts";
import { locales, defaultLocale, type Locale } from "@/i18n";

export async function generateMetadata({
  params,
}: {
  params: { locale: string };
}): Promise<Metadata> {
  const locale = locales.includes(params.locale as Locale)
    ? (params.locale as Locale)
    : defaultLocale;
  const t = await getTranslations({ locale, namespace: "meta.blog" });

  return buildPageMetadata({
    locale,
    path: "/blog",
    title: t("title"),
    description: t("description"),
  });
}

export default async function BlogIndexPage({
  params,
}: {
  params: { locale: string };
}) {
  const locale = locales.includes(params.locale as Locale)
    ? (params.locale as Locale)
    : defaultLocale;
  const t = await getTranslations({ locale, namespace: "blog" });
  const posts = getPostsForLocale(locale);

  return (
    <main className="relative w-full min-h-screen">
      <SectionHeader />
      <div className="max-w-3xl mx-auto px-6 py-16">
        <div className="space-y-1 mb-10">
          <h1 className="font-display text-2xl font-bold text-[var(--text-primary)]">
            {t("title")}
          </h1>
          <p className="text-sm text-[var(--text-muted)]">{t("subtitle")}</p>
        </div>

        {posts.length === 0 ? (
          <Card padding="lg">
            <p className="text-sm text-[var(--text-muted)]">{t("empty")}</p>
          </Card>
        ) : (
          <ul className="space-y-4">
            {posts.map((post) => (
              <li key={post.slug}>
                <Link href={`/${locale}/blog/${post.slug}`}>
                  <Card padding="lg" className="space-y-2 cursor-pointer">
                    <h2 className="font-display text-lg font-semibold text-[var(--text-primary)]">
                      {post.title}
                    </h2>
                    <p className="text-sm leading-relaxed text-[var(--text-muted)]">
                      {post.description}
                    </p>
                    <time
                      dateTime={post.date}
                      className="block text-xs text-[var(--text-muted)] opacity-75"
                    >
                      {post.date}
                    </time>
                  </Card>
                </Link>
              </li>
            ))}
          </ul>
        )}
      </div>
    </main>
  );
}
