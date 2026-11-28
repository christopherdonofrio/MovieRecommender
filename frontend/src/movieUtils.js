// Split the backend's formatted title, e.g.
// "The Lives of Others (Das leben der Anderen) (2006)",
// into its main title, alternate title, and year.
export function parseTitle(fullTitle) {
  let rest = String(fullTitle).trim();
  let year = null;
  let alternate = null;

  const yearMatch = rest.match(/\s*\((\d{4})\)$/);
  if (yearMatch) {
    year = yearMatch[1];
    rest = rest.slice(0, yearMatch.index).trim();
  }

  const alternateMatch = rest.match(/\s*\(([^()]*)\)$/);
  if (alternateMatch) {
    alternate = alternateMatch[1];
    rest = rest.slice(0, alternateMatch.index).trim();
  }

  return { title: rest, alternate, year };
}

// Cache posters so re-rendering doesn't refetch them
const posterCache = new Map();

// Look up a poster through Wikipedia's public API (no key needed).
// Searches for the film's article and returns its lead image, or null.
export async function fetchPoster(title, year) {
  const key = `${title}|${year}`;
  if (posterCache.has(key)) return posterCache.get(key);

  const params = new URLSearchParams({
    action: "query",
    format: "json",
    origin: "*",
    generator: "search",
    gsrsearch: `${title} ${year ?? ""} film`,
    gsrlimit: "1",
    prop: "pageimages",
    piprop: "thumbnail",
    pithumbsize: "400",
    // most posters are non-free images, which are excluded by default
    pilicense: "any",
  });

  const request = fetch(`https://en.wikipedia.org/w/api.php?${params}`)
    .then((response) => response.json())
    .then((data) => {
      const pages = Object.values(data.query?.pages ?? {});
      return pages[0]?.thumbnail?.source ?? null;
    })
    .catch(() => null);

  posterCache.set(key, request);
  return request;
}

export function letterboxdSearchUrl(title, year) {
  const query = year ? `${title} ${year}` : title;
  return `https://letterboxd.com/search/films/${encodeURIComponent(query)}/`;
}
