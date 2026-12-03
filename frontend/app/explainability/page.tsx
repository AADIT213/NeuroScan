"use client";
import { useState } from "react";
import { ArrowRight, Layers3, LoaderCircle, Sparkles } from "lucide-react";
import { EmptyState, PageHeader } from "@/components/page";
import { api, ApiError } from "@/lib/api";
import { useAnalysis } from "@/lib/analysis-context";

type GradCAMLayer = "layer3" | "layer4";

export default function ExplainabilityPage() {
  const { file, previewUrl, prediction, explanation, setExplanation } = useAnalysis();
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState<string>();
  const [selectedLayer,setSelectedLayer]=useState<GradCAMLayer>("layer4");
  async function explain(){
    if(!file||!prediction||busy)return;
    setBusy(true);setError(undefined);
    try{setExplanation(await api.explain(file,prediction.predicted_class,selectedLayer));}
    catch(e){setError(e instanceof ApiError?e.message:"Explainability failed. Check that the API is running and try again.");}
    finally{setBusy(false);}
  }
  if(!prediction||!file)return <><PageHeader eyebrow="Step 03 · Interpretation" title="Explore model attention" description="Generate Grad-CAM visualizations for a completed MRI analysis."/><EmptyState title="No analysis available" description="Run an analysis first, then request explainability for the image held in this session."/></>;
  const current=explanation?.target_layer===selectedLayer;
  return <div className="space-y-7 fade-up">
    <PageHeader eyebrow="Step 03 · Interpretation" title="Explore model attention" description="Compare two feature layers and inspect the regions that contributed to the selected model output."/>
    <section className="card">
      <div className="flex flex-wrap items-center justify-between gap-5"><div><p className="eyebrow">Grad-CAM configuration</p><h2 className="section-title mt-2">Choose a feature layer</h2><p className="section-subtitle">The selected layer is passed directly to the existing Grad-CAM API.</p></div><div className="flex flex-wrap gap-2">
        <button onClick={()=>setSelectedLayer("layer4")} className={`layer-choice ${selectedLayer==="layer4"?"layer-choice-active":""}`}><Layers3 size={15}/> Layer 4 <small>7 × 7</small></button>
        <button onClick={()=>setSelectedLayer("layer3")} className={`layer-choice ${selectedLayer==="layer3"?"layer-choice-active":""}`}><Layers3 size={15}/> Layer 3 <small>14 × 14</small></button>
      </div></div>
      <div className="mt-5 flex flex-wrap items-center justify-between gap-3 rounded-xl bg-[#f5f6f0] p-4"><div className="text-[11px] text-[#68766c]"><strong className="capitalize text-[#354b3b]">{prediction.predicted_class}</strong> · current prediction target</div><button onClick={explain} disabled={busy} className="button-primary disabled:opacity-50">{busy?<><LoaderCircle size={15} className="animate-spin"/> Generating…</>:<><Sparkles size={15}/>{current?"Regenerate visualization":"Generate Grad-CAM"}<ArrowRight size={14}/></>}</button></div>
      {error&&<p role="alert" className="notice-error mt-4">{error}</p>}
      <p className="mt-4 text-[10px] leading-5 text-[#8a9187]">Layer 4 captures deeper, more semantic features. Layer 3 retains finer spatial detail. A higher-resolution map does not guarantee more reliable localization.</p>
    </section>
    {explanation&&<section className="space-y-4">
      {!current&&<div className="notice-banner">Displayed result is from {explanation.target_layer}. Generate again to view {selectedLayer}.</div>}
      <div className="grid gap-4 lg:grid-cols-3">
        <figure className="visual-card"><figcaption><span>01</span> Original MRI</figcaption>{previewUrl&&<img src={previewUrl} alt="Original uploaded MRI" className="visual-image"/>}</figure>
        <figure className="visual-card"><figcaption><span>02</span> Activation heatmap</figcaption><img src={`data:${explanation.image_encoding},${explanation.heatmap_base64}`} alt="Grad-CAM activation heatmap" className="visual-image"/></figure>
        <figure className="visual-card"><figcaption><span>03</span> MRI overlay</figcaption><img src={`data:${explanation.image_encoding},${explanation.overlay_base64}`} alt="Grad-CAM heatmap overlaid on MRI" className="visual-image"/></figure>
      </div>
      <div className="rounded-xl border border-[#e2e3d9] bg-white/70 p-4 text-[10px] leading-5 text-[#818a80]">Target class: <strong className="capitalize text-[#526b57]">{explanation.target_class}</strong> · Target layer: <strong>{explanation.target_layer}</strong>. {explanation.disclaimer} Grad-CAM indicates model activation, not a verified tumour boundary or clinical localization.</div>
    </section>}
    {!explanation&&<div className="analysis-empty"><Layers3 size={25}/><strong>No visualization generated yet</strong><span>Select a layer and generate a heatmap for the current prediction.</span></div>}
  </div>;
}
