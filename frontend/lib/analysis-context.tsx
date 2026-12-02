"use client";
import React from "react";
import { createContext, useContext, useEffect, useMemo, useState } from "react";
import type { AnalysisModelInfo, ExplainResponse, PredictResponse } from "@/lib/api";

export type HistoryEntry = {
  id: string;
  timestamp: string;
  prediction: PredictResponse;
  model: AnalysisModelInfo;
};
type AnalysisContextValue = {
  file?: File; previewUrl?: string; prediction?: PredictResponse; explanation?: ExplainResponse;
  history: HistoryEntry[]; comparisonIds: string[];
  setAnalysis: (file: File, prediction: PredictResponse, model: AnalysisModelInfo) => void;
  setExplanation: (explanation: ExplainResponse) => void;
  clearAnalysis: () => void; clearHistory: () => void;
  toggleComparison: (id: string) => void;
};
const AnalysisContext = createContext<AnalysisContextValue | null>(null);

export function AnalysisProvider({ children }: { children: React.ReactNode }) {
  const [file, setFile] = useState<File>(); const [previewUrl, setPreviewUrl] = useState<string>();
  const [prediction, setPrediction] = useState<PredictResponse>(); const [explanation, setExplanation] = useState<ExplainResponse>();
  const [history, setHistory] = useState<HistoryEntry[]>([]); const [comparisonIds, setComparisonIds] = useState<string[]>([]);
  useEffect(() => () => { if (previewUrl) URL.revokeObjectURL(previewUrl); }, [previewUrl]);
  const value = useMemo(() => ({ file, previewUrl, prediction, explanation, history, comparisonIds,
    setAnalysis: (nextFile: File, nextPrediction: PredictResponse, model: AnalysisModelInfo) => { if (previewUrl) URL.revokeObjectURL(previewUrl); setFile(nextFile); setPreviewUrl(URL.createObjectURL(nextFile)); setPrediction(nextPrediction); setExplanation(undefined); setHistory(previous => [...previous, { id: nextPrediction.request_id, timestamp: new Date().toISOString(), prediction: nextPrediction, model }]); },
    setExplanation, clearAnalysis: () => { if (previewUrl) URL.revokeObjectURL(previewUrl); setFile(undefined); setPreviewUrl(undefined); setPrediction(undefined); setExplanation(undefined); },
    clearHistory: () => { setHistory([]); setComparisonIds([]); },
    toggleComparison: (id: string) => setComparisonIds(previous => previous.includes(id) ? previous.filter(item => item !== id) : [...previous, id]),
  }), [file, previewUrl, prediction, explanation, history, comparisonIds]);
  return <AnalysisContext.Provider value={value}>{children}</AnalysisContext.Provider>;
}
export function useAnalysis() { const value = useContext(AnalysisContext); if (!value) throw new Error("useAnalysis must be used inside AnalysisProvider"); return value; }
