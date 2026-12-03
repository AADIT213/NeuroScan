import type { Metadata } from "next"; import "./globals.css"; import { Shell } from "@/components/shell"; import { AnalysisProvider } from "@/lib/analysis-context";
export const metadata: Metadata = { title: "NeuroScan | Educational MRI Research", description: "Educational brain MRI analysis and learning platform." };
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) { return <html lang="en"><body><AnalysisProvider><Shell>{children}</Shell></AnalysisProvider></body></html> }
