import { useEffect, useState, useRef } from "react";
import MovieCard from "./MovieCard";
import ManualRatings, { MIN_RATINGS } from "./ManualRatings";

// Set VITE_API_URL in production 
// at the deployed backend. Falls back to the local dev server otherwise.
const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const TOTAL_RECOMMENDATIONS = 50;
const PAGE_SIZE = 10;

function App() {
  const [mode, setMode] = useState("letterboxd"); // "letterboxd" | "manual"
  const [selectedFile, setSelectedFile] = useState(null);
  const [manualRatings, setManualRatings] = useState([]);
  const [message, setMessage] = useState("");
  const [recommendations, setRecommendations] = useState([]);
  const [visibleCount, setVisibleCount] = useState(PAGE_SIZE);
  const [loading, setLoading] = useState(false);
  const recommendationsRef = useRef(null);

  // The backend scales to zero when idle and takes a while to start, so wake it
  // as soon as the page opens instead of on the visitor's first search
  useEffect(() => {
    fetch(`${API_URL}/`).catch(() => {});
  }, []);

  const ratedMovies = manualRatings.filter((entry) => entry.rating);
  const canSubmit =
    mode === "letterboxd" ? Boolean(selectedFile) : ratedMovies.length >= MIN_RATINGS;

  // Fetch the top 50 once; "Show more" just reveals more of them
  function buildRequest() {
    if (mode === "letterboxd") {
      const formData = new FormData();
      formData.append("file", selectedFile);

      return fetch(`${API_URL}/recommend?top_n=${TOTAL_RECOMMENDATIONS}`, {
        method: "POST",
        body: formData,
      });
    }

    return fetch(`${API_URL}/recommend/manual`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        top_n: TOTAL_RECOMMENDATIONS,
        ratings: ratedMovies.map(({ movie_idx, rating }) => ({ movie_idx, rating })),
      }),
    });
  }

  async function handleSubmit() {
    if (!canSubmit) return;

    setLoading(true);
    setMessage("");

    try {
      const response = await buildRequest();

      if (!response.ok) {
        setMessage(`Request failed (${response.status}). Please try again.`);
        return;
      }

      const data = await response.json();
      const results = data.recommendations || [];

      if (results.length === 0) {
        setMessage(
          "None of your movies matched our database. Try adding more ratings."
        );
      }

      setRecommendations(results);
      setVisibleCount(PAGE_SIZE);

      setTimeout(() => {
        recommendationsRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "start",
        });
      }, 100);
    } catch {
      setMessage("Couldn't reach the server. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  function switchMode(nextMode) {
    setMode(nextMode);
    setMessage("");
  }

  return (
  <main className="recommender-layout">
    <div className="header">
        <a
          className="header-link"
          href="https://github.com/christopherdonofrio/MovieRecommender"
          target="_blank"
          rel="noreferrer"
        >
          GitHub
        </a>

        <h1>Letterboxd Movie Recommender</h1>

        <a
          className="header-link"
          href="https://www.linkedin.com/in/christopher-donofrio7705/"
          target="_blank"
          rel="noreferrer"
        >
          LinkedIn
        </a>

    </div>

    <div className ="container">

      <section className="instructions-panel">


     

        <ul className="instruction-list">
          <li>

            <div>
              <h2>1. Download your Letterboxd data</h2>
              <p>
                Visit your Letterboxd data settings and request an export of your
                account data.
              </p>

              <a
                href="https://letterboxd.com/settings/data/"
                target="_blank"
                rel="noreferrer"
              >
                Open Letterboxd data settings
              </a>
            </div>
          </li>

          <li>

            <div>
              <h2>2. Find the ratings CSV</h2>
              <p>
                Open the downloaded export folder and locate the file named
                <strong> ratings.csv</strong>.
              </p>
            </div>
          </li>

          <li>
            <div>
              <h2>3. Upload your file</h2>
              <p>
                Choose the CSV on the right and click Get Recommendations.
              </p>
            </div>
          </li>
        </ul>
      </section>

      <section className="upload-panel">
        <div className="upload-card">
          {mode === "letterboxd" ? (
            <>
              <h2>Upload your ratings</h2>

              <p className="upload-description">
                Select the ratings.csv file from your Letterboxd export.
              </p>

              <label className="file-upload">
                <div className="upload-icon">↑</div>

                <span className="upload-title">
                  {selectedFile ? selectedFile.name : "Choose your ratings.csv"}
                </span>

                <span className="upload-subtitle">
                  Click here to browse your files
                </span>

                <input
                  type="file"
                  accept=".csv"
                  onChange={(event) => setSelectedFile(event.target.files[0])}
                />
              </label>
            </>
          ) : (
            <>
              <h2>Rate some movies</h2>

              <p className="upload-description">
                Search for movies you've seen and give each one a rating.
              </p>

              <ManualRatings
                apiUrl={API_URL}
                ratings={manualRatings}
                setRatings={setManualRatings}
              />
            </>
          )}

          <button
            className="recommend-button"
            onClick={handleSubmit}
            disabled={!canSubmit || loading}
          >
            {loading ? (
              <>
                <span className="spinner" /> Getting recommendations…
              </>
            ) : (
              "Get Recommendations"
            )}
          </button>

          {loading && (
            <p className="message loading-note">
              The server may take up to a minute to wake up if it hasn't been
              used recently.
            </p>
          )}

          {message && <p className="message">{message}</p>}

          <button
            type="button"
            className="mode-switch"
            onClick={() =>
              switchMode(mode === "letterboxd" ? "manual" : "letterboxd")
            }
          >
            {mode === "letterboxd"
              ? "I don't use Letterboxd"
              : "Upload a Letterboxd CSV instead"}
          </button>
        </div>

      </section>
    </div>

        {recommendations.length > 0 && (
          <div className="recommendations" ref={recommendationsRef}>
            <h1 className = 'recHeading'>Your Top Recommendations</h1>

            <p className="rec-subheading">
              Ranked by your predicted rating. Click a poster to find it on
              Letterboxd.
            </p>

            <ol className="recommendation-grid">
              {recommendations.slice(0, visibleCount).map((movie, index) => (
                <MovieCard
                  key={`${movie.title}-${index}`}
                  movie={movie}
                  rank={index + 1}
                />
              ))}
            </ol>

            {visibleCount < recommendations.length && (
              <button
                type="button"
                className="show-more"
                onClick={() => setVisibleCount(visibleCount + PAGE_SIZE)}
              >
                Show 10 more
              </button>
            )}
          </div>
        )}

  </main>
);
}

export default App;