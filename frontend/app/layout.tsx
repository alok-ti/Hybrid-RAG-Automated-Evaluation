import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

const applicationName = process.env.NEXT_PUBLIC_APP_NAME?.trim() || "Codebase RAG Engine";

export const metadata: Metadata = {
  title: `${applicationName} · Grounded code answers`,
  description: "Ask grounded questions about indexed GitHub repositories and inspect their source evidence.",
};

export default function RootLayout({ children }: Readonly<{ children: ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
