import type { Metadata } from "next";
import "./tokens.css";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "BBW | British Broadcasting Watch", template: "%s | BBW" },
  description: "A parody watchdog with a serious method: BBC UK News stories, examined claim by claim, with the evidence shown. Not affiliated with the BBC."
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en-GB">
      <body>{children}</body>
    </html>
  );
}
