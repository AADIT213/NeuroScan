"use client";
import Link from "next/link";
import { ArrowRight, Download, Microscope } from "lucide-react";
import { EmptyState, PageHeader } from "@/components/page";
import { useAnalysis } from "@/lib/analysis-context";
import { downloadReport } from "@/lib/report";

export default function ResultsPage(){
 const {prediction,history,explanation}=useAnalysis();
 const entry=prediction?history.find(item=>item.id===prediction.request_id):undefined;
 if(!prediction||!entry)return <><PageHeader eyebrow="Step 02 · Review" title="Prediction results" description="A structured view of the latest model output."/><EmptyState title="No prediction in this session" description="Complete an analysis request to review the model output. Nothing is retained after this browser session."/></>;
 return <div className="space-y-7 fade-up">
  <PageHeader eyebrow="Step 02 · Review" title="Prediction results" description="Review the model output, class distribution and inference metadata." action={<button onClick={()=>downloadReport(entry,explanation)} className="button-secondary"><Download size={15}/> Download report</button>}/>
  <section className="card">
   <div className="flex flex-wrap items-start justify-between gap-4"><div><p className="eyebrow">Predicted class</p><h2 className="mt-2 text-4xl font-semibold capitalize tracking-[-.06em] text-[#2b4032]">{prediction.predicted_class}</h2><p className="mt-2 text-[11px] text-[#818a80]">Request ID · {prediction.request_id}</p></div><div className="rounded-2xl bg-[#edf3eb] px-5 py-4 text-right"><p className="text-[10px] font-semibold uppercase tracking-widest text-[#6e826f]">Raw model score</p><strong className="mt-1 block text-3xl tracking-[-.06em] text-[#426b50]">{(prediction.predicted_score*100).toFixed(3)}<span className="text-base">%</span></strong></div></div>
   <div className="mt-8 grid gap-4 md:grid-cols-2">{Object.entries(prediction.class_scores).map(([name,score])=><div key={name} className="rounded-xl border border-[#e9e9e1] bg-[#fdfdf9] p-4"><div className="mb-3 flex justify-between text-[12px]"><span className="font-semibold capitalize text-[#46564a]">{name}</span><b className="tabular-nums text-[#627766]">{(score*100).toFixed(4)}%</b></div><div className="score-track"><span style={{width:`${Math.max(0,Math.min(1,score))*100}%`}}/></div></div>)}</div>
   <div className="mt-6 grid gap-3 sm:grid-cols-2"><div className="rounded-xl bg-[#f4f5ef] p-4"><p className="text-[10px] font-bold uppercase tracking-widest text-[#849083]">Tumor score · derived</p><p className="mt-2 text-xl font-semibold text-[#426b50]">{(prediction.binary_scores.tumor*100).toFixed(4)}%</p></div><div className="rounded-xl bg-[#f4f5ef] p-4"><p className="text-[10px] font-bold uppercase tracking-widest text-[#849083]">No-tumor score · derived</p><p className="mt-2 text-xl font-semibold text-[#426b50]">{(prediction.binary_scores.no_tumor*100).toFixed(4)}%</p></div></div>
   <p className="mt-6 text-[10px] leading-5 text-[#899087]">{prediction.disclaimer} Raw Softmax and derived scores are not calibrated probabilities and must not be used for diagnosis.</p>
  </section>
  <section className="grid gap-4 sm:grid-cols-2"><div className="card"><Microscope className="text-[#66866c]" size={20}/><p className="eyebrow mt-4">Model architecture</p><p className="mt-2 text-lg font-semibold text-[#35483a]">{String(entry.model.architecture??"ResNet18")}</p><p className="mt-1 text-[10px] text-[#899087]">Inference metadata recorded with this request</p></div><div className="card"><p className="eyebrow">Preprocessing version</p><p className="mt-2 text-lg font-semibold text-[#35483a]">{entry.model.preprocessing_version}</p><p className="mt-1 text-[10px] text-[#899087]">Input normalization and image preparation metadata</p></div></section>
  <div className="flex flex-wrap gap-3"><Link href="/explainability" className="button-primary">Explore Grad-CAM <ArrowRight size={15}/></Link><Link href="/analysis" className="button-secondary">Analyze another scan</Link></div>
 </div>;
}
