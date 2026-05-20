import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RepAI — AI Gym Workout Tracker",
  description:
    "Real-time AI-powered workout tracking with rep counting, form scoring, and exercise classification.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen antialiased">
        {children}
      </body>
    </html>
  );
}
