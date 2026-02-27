/**
 * Domain Prediction Component
 *
 * Displays predicted website domain
 */

interface Props {
  domain: string;
}

const getDomainColor = (domain: string) => {
  switch (domain.toLowerCase()) {
    case "ecommerce":
      return "bg-green-100 text-green-700";
    case "blog":
      return "bg-purple-100 text-purple-700";
    case "saas":
      return "bg-blue-100 text-blue-700";
    case "education":
      return "bg-yellow-100 text-yellow-700";
    case "news":
      return "bg-red-100 text-red-700";
    default:
      return "bg-gray-100 text-gray-700";
  }
};

const DomainPrediction: React.FC<Props> = ({ domain }) => {
  return (
    <div className="bg-white p-6 rounded-xl shadow-md">

      <h3 className="text-xl font-semibold mb-4">
        Predicted Domain
      </h3>

      <div
        className={`inline-block px-6 py-3 rounded-full text-lg font-medium ${getDomainColor(
          domain
        )}`}
      >
        {domain.toUpperCase()}
      </div>

    </div>
  );
};

export default DomainPrediction;
