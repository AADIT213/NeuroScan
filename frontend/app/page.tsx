"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import {
  Activity, ArrowRight, ArrowUpRight, Brain, CircleDot,
  Database, FlaskConical, ScanLine, ShieldCheck, Sparkles, Workflow, LoaderCircle,
} from "lucide-react";
import { api, ApiError, ModelInfoResponse, ReadinessResponse, PredictResponse } from "@/lib/api";
import { StatusBadge } from "@/components/status";
import { useAnalysis } from "@/lib/analysis-context";

const slogans = [
  "Understanding the image.",
  "Exploring the patterns.",
  "Interpreting the model.",
];

export default function Dashboard() {
  const [info, setInfo] = useState<ModelInfoResponse>();
  const [readiness, setReadiness] = useState<ReadinessResponse>();
  const [error, setError] = useState<string>();
  const [lineIndex, setLineIndex] = useState(0);
  const [typed, setTyped] = useState("");
  const [deleting, setDeleting] = useState(false);
  const [demoBusy,setDemoBusy]=useState(false);
  const [demoError,setDemoError]=useState<string>();
  const [demoPrediction,setDemoPrediction]=useState<PredictResponse>();
  const {setAnalysis}=useAnalysis();

  useEffect(() => {
    Promise.all([api.modelInfo(), api.ready()])
      .then(([model, ready]) => { setInfo(model); setReadiness(ready); })
      .catch((e) => setError(e instanceof ApiError ? e.message : "Unable to reach the NeuroScan API."));
  }, []);

  useEffect(() => {
    const full = slogans[lineIndex];
    const delay = deleting ? 34 : 66;
    const timer = window.setTimeout(() => {
      if (!deleting && typed.length < full.length) setTyped(full.slice(0, typed.length + 1));
      else if (!deleting) setDeleting(true);
      else if (typed.length > 0) setTyped(typed.slice(0, -1));
      else { setDeleting(false); setLineIndex((lineIndex + 1) % slogans.length); }
    }, !deleting && typed.length === full.length ? 1450 : deleting && typed.length === 0 ? 280 : delay);
    return () => window.clearTimeout(timer);
  }, [typed, deleting, lineIndex]);

  async function runDemo(){
    if(demoBusy) return;
    setDemoBusy(true); setDemoError(undefined);
    try{
      const response=await fetch("/neuroscan-demo-mri.png");
      if(!response.ok) throw new Error("The bundled demo image could not be loaded.");
      const blob=await response.blob();
      const sample=new File([blob],"neuroscan-demo-mri.png",{type:"image/png"});
      const [prediction,model]=await Promise.all([api.predict(sample),api.modelInfo()]);
      setAnalysis(sample,prediction,{architecture:model.architecture,metadata:model.metadata,preprocessing_version:model.preprocessing_version});
      setDemoPrediction(prediction);
    }catch(e){setDemoError(e instanceof Error?e.message:"Demo inference failed. Check that the API is running.");}
    finally{setDemoBusy(false);}
  }

  const steps = [
    { n: "01", title: "Explore the demo", desc: "See an example scan and understand the model workflow.", href: "/#demo", icon: Brain },
    { n: "02", title: "Upload an MRI", desc: "Choose a non-identifiable image for analysis.", href: "/analysis", icon: ScanLine },
    { n: "03", title: "Review & explain", desc: "Inspect class scores and compare Grad-CAM layers.", href: "/analysis", icon: CircleDot },
    { n: "04", title: "Explore experiments", desc: "Review validation metrics and saved research runs.", href: "/experiments", icon: FlaskConical },
  ];

  return (
    <div className="space-y-8 fade-up">
      <section className="landing-hero relative overflow-hidden">
        <div className="hero-grain" />
        <div className="hero-decoration" aria-hidden="true">
          <div className="hero-ring hero-ring-one" /><div className="hero-ring hero-ring-two" />
          <div className="hero-glow" />
        </div>
        <div className="relative z-10 max-w-[760px]">
          <div className="hero-kicker"><span className="hero-kicker-dot" /><Sparkles size={13}/> BRAIN IMAGING · MACHINE LEARNING RESEARCH</div>
          <p className="mt-9 text-[11px] font-bold uppercase tracking-[.28em] text-[#718675]">Introducing</p>
          <h1 className="neuroscan-wordmark mt-2">Neuro<span>Scan</span><i className="wordmark-sparkle" aria-hidden="true" /></h1>
          <div className="slogan-line mt-5" aria-live="polite" aria-label="Rotating NeuroScan slogans">
            <span>{typed}</span><span className="typing-caret" aria-hidden="true" />
          </div><p className="typewriter-hint">A closer look at brain imaging and model behaviour</p>
          <p className="mt-5 max-w-[570px] text-[14px] leading-7 text-[#69776c] sm:text-[15px]">
            An educational brain MRI research platform to explore four-class classification, model behaviour and visual explainability.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link href="/analysis" className="button-primary">Explore NeuroScan <ArrowRight size={16}/></Link>
            <a href="#demo" className="button-secondary">See the live-demo preview <ArrowUpRight size={15}/></a>
          </div>
          <div className="mt-8 flex flex-wrap gap-x-6 gap-y-2 text-[10px] font-medium text-[#788579]">
            <span className="flex items-center gap-1.5"><ShieldCheck size={13} className="text-[#66856e]"/> No account required</span>
            <span className="flex items-center gap-1.5"><Database size={13} className="text-[#66856e]"/> Session-only history</span>
            <span className="flex items-center gap-1.5"><Activity size={13} className="text-[#66856e]"/> Local model inference</span>
          </div>
        </div>
        <div className="hero-index hidden lg:block"><span>NS</span><small>01 / RESEARCH INTERFACE</small></div>
      </section>

      <section id="demo" className="demo-section scroll-mt-24">
        <div className="section-heading">
          <div><p className="eyebrow">A guided first look</p><h2 className="section-title">See NeuroScan in action.</h2><p className="section-subtitle">Try the bundled sample image with your currently loaded model. The result is generated live by the API, not a fabricated score.</p></div>
          <span className="demo-label"><span/> RUNNABLE MODEL DEMO</span>
        </div>
        <div className="demo-card">
          <div className="demo-image-wrap">
            <img src="/neuroscan-demo-mri.png" alt="Illustrative grayscale axial brain MRI sample for the NeuroScan demonstration" className="demo-mri-image"/>
            <span className="image-corner-tag">SYNTHETIC SAMPLE · AXIAL VIEW</span>
            <div className="image-scanline"/>
          </div>
          <div className="demo-output">
            <div className="flex items-center justify-between gap-3"><span className="eyebrow">Live sample inference</span><span className="demo-pill"><span/> DEMO IMAGE</span></div>
            {demoPrediction ? (
              <div className="mt-5" aria-live="polite">
                <div className="flex items-center justify-between gap-3">
                  <h3 className="text-[25px] font-semibold tracking-[-.04em] text-[var(--ink)]">Sample result</h3>
                  <span className="demo-pill"><span/> INFERENCE COMPLETE</span>
                </div>
                <div className="mt-4 rounded-2xl border border-[var(--line)] bg-[var(--surface-soft)] p-4">
                  <p className="text-[10px] font-bold uppercase tracking-[.18em] text-[var(--muted)]">Predicted class</p>
                  <div className="mt-1 flex flex-wrap items-baseline justify-between gap-2">
                    <strong className="text-2xl capitalize text-[var(--ink)]">{demoPrediction.predicted_class}</strong>
                    <span className="text-lg font-semibold tabular-nums text-[var(--accent)]">{(demoPrediction.predicted_score * 100).toFixed(2)}%</span>
                  </div>
                  <div className="mt-4 space-y-3">
                    {Object.entries(demoPrediction.class_scores).map(([name, score]) => (
                      <div key={name}>
                        <div className="mb-1 flex justify-between gap-3 text-[11px]">
                          <span className="capitalize text-[var(--ink)]">{name}</span>
                          <span className="tabular-nums text-[var(--muted)]">{(score * 100).toFixed(3)}%</span>
                        </div>
                        <div className="h-2 overflow-hidden rounded-full bg-[var(--track)]">
                          <div className="h-full rounded-full bg-[var(--accent)] transition-[width] duration-700" style={{width:`${Math.max(0,Math.min(1,score))*100}%`}}/>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
                <div className="mt-4 flex flex-wrap gap-2">
                  <Link href="/results" className="button-primary">Full results <ArrowRight size={14}/></Link>
                  <Link href="/explainability" className="button-secondary">Explore Grad-CAM <ArrowUpRight size={14}/></Link>
                  <button type="button" onClick={() => setDemoPrediction(undefined)} className="button-secondary">Run again</button>
                </div>
              </div>
            ) : (
              <>
                <h3 className="mt-5 text-[25px] font-semibold tracking-[-.04em] text-[var(--ink)]">Run the sample</h3>
                <p className="mt-1 text-[11px] text-[var(--muted)]">The bundled synthetic reference image is sent to your running ResNet18 API.</p>
                <button type="button" onClick={runDemo} disabled={demoBusy} className="button-primary mt-5 w-full">{demoBusy?<><LoaderCircle size={15} className="animate-spin"/> Running inference…</>:<>Run demo prediction <ArrowRight size={15}/></>}</button>
              </>
            )}
            {demoError&&<p role="alert" className="mt-3 rounded-xl border border-red-200 bg-red-50 p-3 text-xs text-red-800">{demoError}</p>}
            <p className="demo-footnote">The image is synthetic and is only for demonstrating the software workflow. Its model output is not a meaningful medical assessment. Scores are not calibrated probabilities.</p>
          </div>
        </div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <article className="card"><div className="flex items-center justify-between"><span className="text-[11px] font-semibold text-[#737c72]">API connection</span><span className="rounded-xl bg-[#e8f0e9] p-2 text-[#477b68]"><Activity size={17}/></span></div><div className="mt-4">{error?<StatusBadge state="offline" label="Unavailable"/>:readiness?<StatusBadge state={readiness.ready?"ok":"offline"} label={readiness.ready?"Model ready":"Model unavailable"}/>:<StatusBadge state="loading" label="Checking service"/>}</div><p className="mt-3 text-[10px] text-[#8a9187]">{readiness?.ready?"Inference service is ready":error?error:"Checking backend and model status"}</p></article>
        <article className="card"><div className="flex items-center justify-between"><span className="text-[11px] font-semibold text-[#737c72]">Supported classes</span><span className="rounded-xl bg-[#f0eee5] p-2 text-[#8a754e]"><Brain size={17}/></span></div><p className="metric-number mt-3 text-[34px] font-semibold text-[#25362c]">{info?.classes.length??"—"}</p><p className="mt-1 text-[10px] text-[#8a9187]">Four-class classification task</p></article>
        <article className="card"><div className="flex items-center justify-between"><span className="text-[11px] font-semibold text-[#737c72]">Model architecture</span><span className="rounded-xl bg-[#e8f0e9] p-2 text-[#477b68]"><Workflow size={17}/></span></div><p className="mt-3 truncate text-[21px] font-semibold tracking-tight text-[#25362c]">{info?.architecture??"ResNet18"}</p><p className="mt-1 text-[10px] text-[#8a9187]">Configured inference model</p></article>
        <article className="card"><div className="flex items-center justify-between"><span className="text-[11px] font-semibold text-[#737c72]">Data retention</span><span className="rounded-xl bg-[#f0eee5] p-2 text-[#8a754e]"><ShieldCheck size={17}/></span></div><p className="mt-3 text-[21px] font-semibold tracking-tight text-[#25362c]">Transient</p><p className="mt-1 text-[10px] text-[#8a9187]">No persistent browser image storage</p></article>
      </section>

      <section className="grid gap-5 xl:grid-cols-[1.4fr_.8fr]">
        <div className="card"><div className="flex flex-wrap items-start justify-between gap-3"><div><p className="eyebrow">Your path through NeuroScan</p><h2 className="section-title mt-2">Four steps. One clear workflow.</h2><p className="section-subtitle mt-1">Move from a sample or uploaded scan to model interpretation and research.</p></div><span className="rounded-full bg-[#edf2eb] px-3 py-1.5 text-[9px] font-bold uppercase tracking-wider text-[#587761]">Getting started</span></div>
          <div className="mt-7 grid gap-3 sm:grid-cols-2">{steps.map(step=>{const Icon=step.icon;return <Link key={step.n} href={step.href} className="workflow-step"><span className="workflow-icon"><Icon size={18}/></span><span className="min-w-0 flex-1"><span className="flex items-center justify-between"><span className="text-[13px] font-semibold text-[#2e4034]">{step.title}</span><span className="text-[9px] font-bold tracking-widest text-[#91a092]">{step.n}</span></span><span className="mt-1 block text-[10px] leading-5 text-[#7b857a]">{step.desc}</span></span><ArrowUpRight className="workflow-arrow" size={15}/></Link>})}</div>
        </div>
        <div className="card flex flex-col"><p className="eyebrow">Model scope</p><h2 className="section-title mt-2">Four classification labels.</h2><div className="soft-grid relative mt-5 flex min-h-[120px] items-center justify-center overflow-hidden rounded-2xl border border-[#e4e7dc] bg-[#f6f7f0]"><div className="absolute h-32 w-32 rounded-full border border-[#b6cbb8]"/><div className="absolute h-24 w-24 rounded-full border border-[#c5d5c5]"/><div className="absolute h-16 w-16 rounded-full bg-[#dce9dc] shadow-[0_0_35px_rgba(88,130,96,.2)]"/><div className="relative flex h-10 w-10 items-center justify-center rounded-full bg-[#527b61] text-white shadow-lg"><Brain size={19}/></div></div><div className="mt-5 space-y-3">{["Glioma","Meningioma","No tumor","Pituitary"].map(name=><div key={name} className="flex items-center justify-between border-b border-[#eeeee7] pb-2 last:border-0"><span className="text-[11px] font-medium text-[#536055]">{name}</span><span className="h-1.5 w-1.5 rounded-full bg-[#7fa287]"/></div>)}</div></div>
      </section>
      <section className="disclaimer-strip"><ShieldCheck size={18}/><div><p className="text-[11px] font-semibold">Educational and research use only</p><p className="mt-1 text-[10px] leading-5">Model outputs are experimental, uncalibrated and not intended for diagnosis or patient care. Do not upload identifiable patient data.</p></div><Link href="/analysis">Open analysis <ArrowRight size={13}/></Link></section>
    </div>
  );
}
