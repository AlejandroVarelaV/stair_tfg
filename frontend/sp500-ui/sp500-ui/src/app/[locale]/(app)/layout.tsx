import { SectionHeader } from "@/components/common";

export default function AppGroupLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <>
      <SectionHeader />
      <div className="relative">{children}</div>
    </>
  );
}
