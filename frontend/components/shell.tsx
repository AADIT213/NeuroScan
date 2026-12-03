"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { ShieldCheck, Menu, X, Activity, Moon, Sun } from "lucide-react";
import { useEffect, useState } from "react";
import { navigation } from "@/lib/navigation";

export function Shell({ children }: { children: React.ReactNode }) {
  const path=usePathname(); const [open,setOpen]=useState(false);
  const [theme,setTheme]=useState<"light"|"dark">("light");
  useEffect(()=>{
    const saved=window.localStorage.getItem("neuroscan-theme");
    const next=saved==="dark"?"dark":"light";
    setTheme(next); document.documentElement.dataset.theme=next;
  },[]);
  function toggleTheme(){
    const next=theme==="light"?"dark":"light";
    setTheme(next); document.documentElement.dataset.theme=next;
    window.localStorage.setItem("neuroscan-theme",next);
  }
  return <div className="app-shell">
    {open&&<button aria-label="Close navigation overlay" onClick={()=>setOpen(false)} className="fixed inset-0 z-30 bg-black/35 md:hidden"/>}
    <aside className={`sidebar fixed inset-y-0 left-0 z-40 flex w-[278px] flex-col px-5 py-6 transition-transform duration-300 md:translate-x-0 ${open?"translate-x-0":"-translate-x-full"}`}>
      <div className="mb-10 flex items-center justify-between px-2">
        <Link href="/" onClick={()=>setOpen(false)} className="flex items-center gap-3">
          <span className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#a9cbb2]/15 text-[#c5dfca]"><Activity size={21}/></span>
          <span><span className="block text-[17px] font-semibold tracking-tight sidebar-brand">NeuroScan</span><span className="mt-0.5 block text-[9px] font-semibold uppercase tracking-[.2em] sidebar-caption">Research studio</span></span>
        </Link>
        <button className="rounded-lg p-2 text-white/70 hover:bg-white/10 md:hidden" onClick={()=>setOpen(false)} aria-label="Close navigation"><X size={18}/></button>
      </div>
      <div className="mb-3 px-3 text-[9px] font-bold uppercase tracking-[.22em] text-[#91a596]">Workspace</div>
      <nav className="space-y-1.5">{navigation.map(item=>{const active=item.href==="/" ? path==="/" : path.startsWith(item.href);const Icon=item.icon;return <Link key={item.href} href={item.href} onClick={()=>setOpen(false)} className={`sidebar-link ${active?"sidebar-link-active":""}`}><Icon size={18} strokeWidth={1.8}/><span className="min-w-0"><span className="block text-[13px] font-semibold">{item.label}</span><span className="sidebar-caption mt-0.5 block text-[10px]">{item.description}</span></span></Link>})}</nav>
      <div className="mt-auto rounded-2xl border border-white/10 bg-white/[.045] p-4">
        <div className="mb-3 flex h-8 w-8 items-center justify-center rounded-xl bg-[#a9cbb2]/10 text-[#b9d8c0]"><ShieldCheck size={16}/></div>
        <p className="text-[11px] font-semibold text-[#e6eee6]">Research use only</p>
        <p className="mt-1 text-[10px] leading-relaxed text-[#a9b9aa]">Educational prototype. Not intended for diagnosis or patient care.</p>
        <div className="mt-3 flex items-center gap-1 text-[10px] font-medium text-[#c1d8c5]"><span className="h-1.5 w-1.5 rounded-full bg-[#9bc6a5]"/> Privacy-first session</div>
      </div>
    </aside>
    <main className="min-h-screen md:pl-[278px]">
      <header className="main-header sticky top-0 z-20 flex h-[68px] items-center justify-between px-5 sm:px-8 lg:px-11">
        <button className="rounded-xl border border-[#dedfd5] bg-white p-2 text-[#33483b] md:hidden" onClick={()=>setOpen(true)} aria-label="Open navigation"><Menu size={19}/></button>
        <div className="ml-auto flex items-center gap-3">
          <span className="hidden items-center gap-2 text-[11px] font-medium text-[var(--muted)] sm:flex"><span className="h-2 w-2 rounded-full bg-[#6c9a78]"/> Local research environment</span>
          <button type="button" onClick={toggleTheme} aria-label={`Switch to ${theme==="light"?"dark":"light"} mode`} title={`Switch to ${theme==="light"?"dark":"light"} mode`} className="theme-toggle">
            <span className="theme-toggle-icon">{theme==="light"?<Moon size={16}/>:<Sun size={16}/>}</span>
            <span className="hidden sm:inline">{theme==="light"?"Dark mode":"Light mode"}</span>
          </button>
        </div>
      </header>
      <div className="mx-auto max-w-[1500px] px-5 py-7 sm:px-8 sm:py-9 lg:px-11 lg:py-10">{children}</div>
    </main>
  </div>;
}
