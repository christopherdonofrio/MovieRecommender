import { useEffect, useRef, useState } from "react";

export const MIN_RATINGS = 5;

const SLOW_SEARCH_MS = 1000; // a search slower than this means the server is asleep
const RETRY_DELAY_MS = 3000;
const GIVE_UP_AFTER_MS = 90000;

// Five stars where the left half of each star gives a half rating
function StarRating({ value, onChange }) {
  const [hover, setHover] = useState(null);
  const shown = hover ?? value ?? 0;

  return (
    <div className="star-rating" onMouseLeave={() => setHover(null)}>
      {[1, 2, 3, 4, 5].map((star) => {
        const fill = Math.max(0, Math.min(1, shown - (star - 1)));

        return (
          <span className="star" key={star}>
            <span className="star-empty">★</span>
            <span className="star-fill" style={{ width: `${fill * 100}%` }}>
              ★
            </span>

            {[star - 0.5, star].map((rating, half) => (
              <button
                key={rating}
                type="button"
                className={`star-hit ${half === 0 ? "left" : "right"}`}
                aria-label={`${rating} stars`}
                onMouseEnter={() => setHover(rating)}
                onClick={() => onChange(rating)}
              />
            ))}
          </span>
        );
      })}

      <span className="star-value">{value ? value.toFixed(1) : "–"}</span>
    </div>
  );
}

function ManualRatings({ apiUrl, ratings, setRatings }) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState([]);
  const [open, setOpen] = useState(false);
  const [status, setStatus] = useState("idle"); // "idle" | "waking" | "error"
  const searchRef = useRef(null);

  // Debounced title search against the backend
  useEffect(() => {
    // the dropdown is hidden below 2 characters, so stale results don't show
    if (query.trim().length < 2) return;

    const controller = new AbortController();
    const { signal } = controller;
    let slowTimer;

    // Requests can fail while the server is starting, so keep retrying for a while
    async function runSearch() {
      const giveUpAt = Date.now() + GIVE_UP_AFTER_MS;
      slowTimer = setTimeout(() => setStatus("waking"), SLOW_SEARCH_MS);

      while (!signal.aborted) {
        try {
          const response = await fetch(
            `${apiUrl}/movies/search?q=${encodeURIComponent(query)}`,
            { signal }
          );
          if (!response.ok) throw new Error(`Search failed (${response.status})`);

          const data = await response.json();
          clearTimeout(slowTimer);
          setResults(data.results || []);
          setStatus("idle");
          setOpen(true);
          return;
        } catch {
          if (signal.aborted) return;
          clearTimeout(slowTimer);

          if (Date.now() >= giveUpAt) {
            setStatus("error");
            return;
          }

          setStatus("waking");
          await new Promise((resolve) => setTimeout(resolve, RETRY_DELAY_MS));
        }
      }
    }

    const timer = setTimeout(runSearch, 250);

    return () => {
      clearTimeout(timer);
      clearTimeout(slowTimer);
      controller.abort();
    };
  }, [query, apiUrl]);

  // Close the dropdown when clicking elsewhere
  useEffect(() => {
    function handleClick(event) {
      if (!searchRef.current?.contains(event.target)) setOpen(false);
    }
    document.addEventListener("mousedown", handleClick);
    return () => document.removeEventListener("mousedown", handleClick);
  }, []);

  function addMovie(movie) {
    setRatings((current) =>
      current.some((entry) => entry.movie_idx === movie.movie_idx)
        ? current
        : [...current, { ...movie, rating: null }]
    );
    setQuery("");
    setResults([]);
    setOpen(false);
  }

  function setRating(movieIdx, rating) {
    setRatings((current) =>
      current.map((entry) =>
        entry.movie_idx === movieIdx ? { ...entry, rating } : entry
      )
    );
  }

  function removeMovie(movieIdx) {
    setRatings((current) =>
      current.filter((entry) => entry.movie_idx !== movieIdx)
    );
  }

  const ratedCount = ratings.filter((entry) => entry.rating).length;

  return (
    <div className="manual-ratings">
      <div className="movie-search" ref={searchRef}>
        <input
          type="text"
          placeholder="Search for a movie you've seen…"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          onFocus={() => results.length && setOpen(true)}
        />

        {open && status === "idle" && query.trim().length >= 2 && (
          <ul className="search-results">
            {results.length === 0 && (
              <li className="search-empty">No matches found</li>
            )}

            {results.map((movie) => (
              <li key={movie.movie_idx}>
                <button type="button" onClick={() => addMovie(movie)}>
                  {movie.title}
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>

      {status !== "idle" && query.trim().length >= 2 && (
        <p className="search-status" role="status">
          {status === "waking" ? (
            <>
              <span className="spinner" /> Waking up the server. This can take up
              to a minute, and results will appear on their own.
            </>
          ) : (
            "Couldn't reach the server. Please try your search again in a moment."
          )}
        </p>
      )}

      <p className="manual-hint">
        {ratedCount < MIN_RATINGS
          ? `Rate at least ${MIN_RATINGS} movies (${ratedCount}/${MIN_RATINGS}). `
          : `${ratedCount} movies rated. `}
        The more movies you add, the more accurate your recommendations will be.
      </p>

      {ratings.length > 0 && (
        <ul className="rated-list">
          {ratings.map((entry) => (
            <li key={entry.movie_idx}>
              <span className="rated-title" title={entry.title}>
                {entry.title}
              </span>

              <StarRating
                value={entry.rating}
                onChange={(rating) => setRating(entry.movie_idx, rating)}
              />

              <button
                type="button"
                className="remove-movie"
                aria-label={`Remove ${entry.title}`}
                onClick={() => removeMovie(entry.movie_idx)}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default ManualRatings;
