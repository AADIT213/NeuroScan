"use client";
import { useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, FileImage, ImagePlus, LoaderCircle, Upload, X, ArrowRight, ShieldCheck } from "lucide-react";
import Link from "next/link";
import { PageHeader } from "@/components/page";
import { api, ApiError } from "@/lib/api";
import { useAnalysis } from "@/lib/analysis-context";
import { ACCEPTED_IMAGE_LABEL, MAX_UPLOAD_BYTES, validateImageFile } from "@/lib/validation";

export default function AnalysisPage() {
  const inputRef = useRef<HTMLInputElement>(null);
  const { file, previewUrl, prediction, setAnalysis } = useAnalysis();
  const [selected, setSelected] = useState<File>();
  const [preview, setPreview] = useState<string>();
  const [error, setError] = useState<string>();
  const [busy, setBusy] = useState(false);

  function choose(next?: File) {
    if (!next) return;
    const issue = validateImageFile(next);
    if (issue) { setError(issue); return; }
    setError(undefined);
    if (preview) URL.revokeObjectURL(preview);
    setSelected(next);
    setPreview(URL.createObjectURL(next));
  }
  function remove() {
    if (preview) URL.revokeObjectURL(preview);
    setSelected(undefined); setPreview(undefined); setError(undefined);
    if (inputRef.current) inputRef.current.value = "";
  }
  async function submit() {
    if (!selected || busy) return;
    setBusy(true); setError(undefined);
    try {
      const [result, model] = await Promise.all([api.predict(selected), api.modelInfo()]);
      setAnalysis(selected, result, { architecture: model.architecture, metadata: model.metadata, preprocessing_version: model.preprocessing_version });
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Analysis failed. Check that the API is running and try again.");
    } finally { setBusy(false); }
  }

  const activeFile = selected ?? file;
  const activePreview = preview ?? previewUrl;
  return <div className="space-y-7 fade-up">
    <PageHeader eyebrow="Step 01 · Analysis" title="Explore an MRI scan" description="Upload a non-identifiable brain MRI image and send it to the local NeuroScan inference API."/>
    <div className="notice-banner"><AlertTriangle size={18}/><span>Educational research only. Do not upload identifiable patient data. Model outputs are not diagnoses or clinical recommendations.</span></div>
    <div className="grid gap-5 xl:grid-cols-[1.15fr_.85fr]">
      <section className="card">
        <div className="mb-5 flex items-center justify-between"><div><p className="eyebrow">Image input</p><h2 className="section-title mt-2">Choose your scan</h2></div><span className="step-chip">01 / 03</span></div>
        <div onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();choose(e.dataTransfer.files[0]);}} onClick={()=>inputRef.current?.click()} role="button" tabIndex={0} onKeyDown={e=>{if(e.key==="Enter"||e.key===" ")inputRef.current?.click();}} className="upload-zone">
          {activePreview ? <img src={activePreview} alt="Selected MRI preview" className="upload-preview"/> : <div className="upload-empty"><span><Upload size={24}/></span><strong>Drop an MRI image here</strong><small>or browse files from your device</small></div>}
          <input ref={inputRef} id="mri-file" type="file" accept="image/jpeg,image/png,image/bmp,image/tiff,image/webp" className="sr-only" onChange={e=>choose(e.target.files?.[0])}/>
        </div>
        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 text-[10px] text-[#899087]"><span>{ACCEPTED_IMAGE_LABEL}</span><span>Up to {MAX_UPLOAD_BYTES/1024/1024} MiB · minimum 32 × 32 px</span></div>
        {activeFile && <div className="file-pill mt-4"><span><FileImage size={16}/>{activeFile.name}</span><button type="button" onClick={remove} aria-label="Remove selected image"><X size={17}/></button></div>}
        <button onClick={submit} disabled={!selected||busy} className="button-primary mt-6 w-full disabled:cursor-not-allowed disabled:opacity-40">{busy?<><LoaderCircle size={16} className="animate-spin"/> Processing image…</>:<>Run educational analysis <ArrowRight size={16}/></>}</button>
        {error&&<p role="alert" className="notice-error mt-4">{error}</p>}
      </section>
      <section className="card">
        <p className="eyebrow">Step 02 · Prediction</p><h2 className="section-title mt-2">Model output</h2>
        {prediction?<><div className="prediction-banner mt-5"><CheckCircle2 size={18}/><div><small>Predicted class</small><strong>{prediction.predicted_class}</strong></div><b>{(prediction.predicted_score*100).toFixed(2)}%</b></div>
          <div className="mt-6 space-y-4">{Object.entries(prediction.class_scores).map(([name,score])=><div key={name}><div className="mb-2 flex justify-between text-[11px]"><span className="font-semibold capitalize text-[#46564a]">{name}</span><span className="tabular-nums text-[#6e7b70]">{(score*100).toFixed(3)}%</span></div><div className="score-track"><span style={{width:`${Math.max(0,Math.min(1,score))*100}%`}}/></div></div>)}</div>
          <div className="mt-6 flex flex-wrap gap-3"><Link href="/results" className="button-primary">Review results <ArrowRight size={15}/></Link><Link href="/explainability" className="button-secondary">Explore Grad-CAM</Link></div>
          <p className="mt-5 text-[10px] leading-5 text-[#899087]">{prediction.disclaimer} Raw Softmax scores are not calibrated probabilities.</p>
        </>:<div className="analysis-empty"><ImagePlus size={25}/><strong>Your prediction will appear here</strong><span>Choose an MRI image and run the model to see its four-class output.</span></div>}
      </section>
    </div>
    <div className="privacy-note"><ShieldCheck size={17}/><span>Images are sent to the configured local API for inference. The frontend keeps the current image in memory for this browser session only.</span></div>
  </div>;
}
