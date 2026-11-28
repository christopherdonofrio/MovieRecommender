import { useEffect, useState } from "react";
import { parseTitle, fetchPoster, letterboxdSearchUrl } from "./movieUtils";

function MovieCard({ movie, rank }) {
  const { title, alternate, year } = parseTitle(movie.title);
  const [poster, setPoster] = useState(undefined); // undefined = still loading

  useEffect(() => {
    let cancelled = false;

    fetchPoster(title, year).then((url) => {
      if (!cancelled) setPoster(url);
    });

    return () => {
      cancelled = true;
    };
  }, [title, year]);

  const score = Number(movie.score);

  return (
    <li className="movie-card" style={{ animationDelay: `${((rank - 1) % 10) * 60}ms` }}>
      <a
        className="poster-link"
        href={letterboxdSearchUrl(title, year)}
        target="_blank"
        rel="noreferrer"
        title={`Find ${title} on Letterboxd`}
      >
        <div className="poster">
          {poster === undefined && <div className="poster-skeleton" />}

          {poster && (
            <img src={poster} alt={`${title} poster`} loading="lazy" />
          )}

          {poster === null && (
            <div className="poster-fallback">
              <span>{title}</span>
            </div>
          )}

          <span className="movie-rank">{rank}</span>
        </div>
      </a>

      <div className="movie-info">
        <h3 title={title}>{title}</h3>
        {alternate && <p className="movie-alternate">{alternate}</p>}

        <div className="movie-meta">
          {year && <span className="movie-year">{year}</span>}
          <span className="movie-score" title="Predicted rating">
            ★ {score.toFixed(1)}
          </span>
        </div>

        <div className="score-bar">
          <div style={{ width: `${(score / 5) * 100}%` }} />
        </div>
      </div>
    </li>
  );
}

export default MovieCard;
