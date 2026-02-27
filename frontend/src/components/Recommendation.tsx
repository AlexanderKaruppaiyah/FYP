/**
 * Recommendations Component
 *
 * Displays list of UX improvement suggestions
 */

interface Props {
  items: string[];
}

const Recommendations: React.FC<Props> = ({ items }) => {
  return (
    <div className="bg-white p-6 rounded-xl shadow-md">

      <h3 className="text-xl font-semibold mb-4">
        Recommendations
      </h3>

      {items.length === 0 ? (
        <p className="text-gray-500">
          No recommendations available.
        </p>
      ) : (
        <ul className="space-y-3">
          {items.map((item, index) => (
            <li
              key={index}
              className="p-4 bg-gray-50 rounded-lg border border-gray-200"
            >
              <div className="flex items-start gap-3">
                <span className="text-blue-600 font-bold">
                  •
                </span>
                <span>{item}</span>
              </div>
            </li>
          ))}
        </ul>
      )}

    </div>
  );
};

export default Recommendations;
