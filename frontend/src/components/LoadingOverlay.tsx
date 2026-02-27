/**
 * Loading Overlay Component
 *
 * Displays spinner during analysis
 */

const LoadingOverlay = () => {
  return (
    <div className="fixed inset-0 bg-black bg-opacity-40 flex items-center justify-center z-50">

      <div className="bg-white p-8 rounded-xl shadow-lg text-center">

        <div className="flex justify-center mb-4">
          <div className="w-12 h-12 border-4 border-blue-500 border-t-transparent rounded-full animate-spin" />
        </div>

        <h2 className="text-xl font-semibold mb-2">
          Analyzing Website...
        </h2>

        <p className="text-gray-500 text-sm">
          Rendering page, running GNN, ML, and semantic models.
          <br />
          This may take a few seconds.
        </p>

      </div>

    </div>
  );
};

export default LoadingOverlay;
