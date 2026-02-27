/**
 * Metrics Panel
 *
 * Displays:
 * - Overall UX Score
 * - Structural Score
 * - Tabular Score
 * - Semantic Score
 */

import type { AnalyzeResponse } from "../services/api";

interface Props {
  result: AnalyzeResponse;
}

const ScoreBar = ({ label, value }: { label: string; value: number }) => {
  const percentage = Math.round(value * 100);

  return (
    <div className="mb-4">
      <div className="flex justify-between mb-1">
        <span className="font-medium">{label}</span>
        <span>{percentage}%</span>
      </div>

      <div className="w-full bg-gray-200 rounded-full h-3">
        <div
          className="bg-blue-600 h-3 rounded-full transition-all duration-500"
          style={{ width: `${percentage}%` }}
        />
      </div>
    </div>
  );
};

const MetricsPanel: React.FC<Props> = ({ result }) => {
  const overallPercentage = Math.round(result.overall_score * 100);

  return (
    <div className="bg-white p-8 rounded-xl shadow-lg">

      {/* Overall Score */}
      <div className="text-center mb-8">
        <h2 className="text-2xl font-semibold mb-2">
          Overall UX Score
        </h2>

        <div className="text-6xl font-bold text-blue-600">
          {overallPercentage}%
        </div>
      </div>

      {/* Individual Scores */}
      <div>
        <ScoreBar label="Structural Score" value={result.structural_score} />
        <ScoreBar label="Tabular Score" value={result.tabular_score} />
        <ScoreBar label="Semantic Score" value={result.semantic_score} />
      </div>

      {/* Metadata */}
      <div className="mt-6 text-sm text-gray-500">
        <p>Device: {result.metadata.device}</p>
        <p>Nodes Processed: {result.metadata.nodes_processed}</p>
      </div>

    </div>
  );
};

export default MetricsPanel;
