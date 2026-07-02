import Image from "next/image";

interface MarketSlideProps {
  src: string;
  alt: string;
}

export function MarketSlide({ src, alt }: MarketSlideProps) {
  return (
    <div className="relative w-full h-full">
      <Image
        src={src}
        alt={alt}
        fill
        className="object-cover"
        priority={false}
      />
    </div>
  );
}

MarketSlide.displayName = "MarketSlide";
