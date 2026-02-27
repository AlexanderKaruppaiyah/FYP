/**
 * URL Input Component
 *
 * Handles:
 * - URL input field
 * - Basic validation
 * - Triggering analysis
 */

import { useState } from "react";

interface Props {
  onAnalyze: (url: string) => void;
}

const URLInput: React.FC<Props> = ({ onAnalyze }) => {
  const [url, setUrl] = useState("");
  const [error, setError] = useState<string | null>(null);

  const validateURL = (value: string): boolean => {
    try {
      new URL(value);
      return true;
    } catch {
      return false;
    }
  };

  const handleSubmit = () => {
    if (!url) {
      setError("Please enter a URL.");
      return;
    }

    if (!validateURL(url)) {
      setError("Please enter a valid URL (include https://).");
      return;
    }

    setError(null);
    onAnalyze(url);
  };

  return (
    <div className="bg-white p-6 rounded-xl shadow-md">

      <div className="flex flex-col md:flex-row gap-4">

        <input
          type="text"
          placeholder="Enter website URL (e.g., https://example.com)"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          className="flex-1 border border-gray-300 rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-blue-500"
        />

        <button
          onClick={handleSubmit}
          className="bg-blue-600 text-white px-6 py-3 rounded-lg hover:bg-blue-700 transition"
        >
          Analyze
        </button>

      </div>

      {error && (
        <div className="mt-3 text-red-600 text-sm">
          {error}
        </div>
      )}

    </div>
  );
};

export default URLInput;
