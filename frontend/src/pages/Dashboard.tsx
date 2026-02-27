/**
 * Dashboard Page
 *
 * Handles:
 * - URL submission
 * - Loading state
 * - Displaying results
 */

import { useState } from "react";
import { analyzeURL} from "../services/api";
import type { AnalyzeResponse } from "../services/api";

import URLInput from "../components/URLInput.tsx";
import MetricsPanel from "../components/MetricsPanel";
import DomainPrediction from "../components/DomainPrediction";
import Recommendations from "../components/Recommendation";
import LoadingOverlay from "../components/LoadingOverlay";

const Dashboard = () => {
  const [loading, setLoading] = useState<boolean>(false);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleAnalyze = async (url: string) => {
    try {
      setLoading(true);
      setError(null);
      setResult(null);

      const response = await analyzeURL({
        url,
        device: "desktop",
      });

      setResult(response);
    } catch (err) {
      setError("Analysis failed. Please check backend server.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gray-100 p-8">
      <div className="max-w-6xl mx-auto">

        <h1 className="text-4xl font-bold text-center mb-8">
          UX Analyzer
        </h1>

        <URLInput onAnalyze={handleAnalyze} />

        {loading && <LoadingOverlay />}

        {error && (
          <div className="mt-6 p-4 bg-red-100 text-red-700 rounded-lg">
            {error}
          </div>
        )}

        {result && (
          <div className="mt-10 space-y-8">

            <MetricsPanel result={result} />

            <DomainPrediction domain={result.domain_prediction} />

            <Recommendations items={result.recommendations} />

          </div>
        )}

      </div>
    </div>
  );
};

export default Dashboard;
