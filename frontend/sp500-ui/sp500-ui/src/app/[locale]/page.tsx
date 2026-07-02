import fs from "fs";
import path from "path";
import { Hero } from "@/components/landing/Hero";
import { Carousel } from "@/components/landing/Carousel";
import { SectionHeader } from "@/components/common/SectionHeader";
import { MarketSectionClient } from "@/components/landing/MarketSectionClient";

const IMAGE_EXTS = new Set([".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif"]);

function getCarouselImages(): string[] {
  const dir = path.join(process.cwd(), "public", "landing");
  try {
    return fs
      .readdirSync(dir)
      .filter((f) => {
        if (f.startsWith(".")) return false;
        return IMAGE_EXTS.has(path.extname(f).toLowerCase());
      })
      .sort()
      .map((f) => `/landing/${encodeURIComponent(f)}`);
  } catch {
    return [];
  }
}

export default function LandingPage() {
  const carouselImages = getCarouselImages();

  return (
    <main className="relative w-full">
      <SectionHeader />

      {/* Mobile: single column, hero centred. lg+: 60/40 split with carousel */}
      <div className="grid h-screen lg:grid-cols-[60%_40%]">
        <div className="relative z-10 flex items-center">
          <Hero />
        </div>

        <div className="relative hidden lg:block">
          <Carousel images={carouselImages} />
        </div>
      </div>
      <section
        id="market-section"
        className="min-h-screen w-full flex flex-col"
      >
        <div className="flex-1 px-4 md:px-8 lg:px-12 py-8">
          <MarketSectionClient />
        </div>
      </section>
    </main>
  );
}
