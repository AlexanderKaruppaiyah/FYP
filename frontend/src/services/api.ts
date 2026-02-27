/**
 * API Service
 * Handles communication with backend FastAPI server
 */

import axios from "axios";

// =====================================================
// Axios Instance
// =====================================================

const API_BASE_URL = "http://127.0.0.1:8000";

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 180000, // 3 minutes (Playwright + ML can take time)
  headers: {
    "Content-Type": "application/json",
  },
});

// =====================================================
// Types
// =====================================================

export interface AnalyzeRequest {
  url: string;
  device?: "desktop" | "mobile";
}

export interface AnalyzeResponse {
  url: string;
  overall_score: number;
  structural_score: number;
  tabular_score: number;
  semantic_score: number;
  domain_prediction: string;
  recommendations: string[];
  metadata: {
    device: string;
    nodes_processed: number;
  };
}

// =====================================================
// API Calls
// =====================================================

export const analyzeURL = async (
  payload: AnalyzeRequest
): Promise<AnalyzeResponse> => {
  const response = await api.post<AnalyzeResponse>("/analyze/", payload);
  return response.data;
};

export default api;
