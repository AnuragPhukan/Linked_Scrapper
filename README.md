# LinkScrapper — AI candidate sourcing

A Flask app that finds candidates on LinkedIn for a given role, using public
search-engine results (X-ray search) and Claude AI for ranking. Optimized for
**Japanese-speaking candidates** by default but works for any language /
nationality.

## What it does

1. You describe a role (title, languages, location, skills, seniority).
2. The app builds a `site:linkedin.com/in` X-ray query and runs it against
   DuckDuckGo (default — no key needed) or Google via SerpAPI.
3. For every public profile in the results, **Gemini 2.5 Flash** (free Google
   AI Studio tier, same `GOOGLE_API_KEY` as search) scores fit, infers spoken
   languages, estimates seniority, and surfaces any contact hints from the
   snippet. Claude is supported as an alternative via `ANTHROPIC_API_KEY`.
   Without any AI key a deterministic heuristic is used.
4. You can save candidates, leave notes, and revisit search history.

> **Why no direct LinkedIn scraping?** Logging into LinkedIn and scraping
> profiles violates their ToS, gets accounts banned in hours, and was the
> central legal issue in *hiQ Labs v. LinkedIn*. X-ray search uses only the
> public summaries that search engines already index. This is the standard
> recruiter technique.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then edit with your keys (both optional)
python app.py          # http://localhost:5000
```

## Deploy to Render

1. Push this repo to GitHub.
2. In Render, click **New → Blueprint** and point it at the repo. The included
   `render.yaml` provisions a free web service.
3. In the service env, set `MONGODB_URI` to your MongoDB Atlas connection
   string and `MONGODB_DB=linkscrapper`.
4. Paste your `GOOGLE_API_KEY` for Gemini ranking, and optionally
   `SERPAPI_KEY` + `SEARCH_PROVIDER=serpapi` for hosted search reliability.

MongoDB Atlas is the persistent database for accounts, searches, saved
candidates, categories, notes, and Excel exports. If your MongoDB password
contains special characters, URL-encode them first: `#` becomes `%23` and `%`
becomes `%25`.

## Search backends

| Backend | Cost | Reliability on Render | When to use |
| --- | --- | --- | --- |
| `duckduckgo` (default) | Free | Iffy — DDG aggressively rate-limits datacenter IPs | Local dev, casual use |
| `google` | Free 100/day, then $5/1k | Excellent | Recommended for hosted use |
| `serpapi` | ~$50/mo for 5k | Excellent | Heavy use, Google parity |

**To enable Google CSE (recommended for Render):**

Google deprecated the "Search the entire web" toggle on new engines — you now have to seed an engine with specific sites, then flip it to web-wide. Workaround:

1. Visit https://programmablesearchengine.google.com/ → **Add**.
2. In **"Sites to search"**, enter `linkedin.com/*` (and optionally `*.linkedin.com/*`). This is what you actually want to search anyway, so this isn't a workaround so much as the right configuration for this app.
3. Create the engine, then open it → **Setup** → **Basics**. (On older accounts you may also see a **"Search the entire web"** toggle — leave it off; we want LinkedIn-only.)
4. Copy the **Search engine ID** → `GOOGLE_CSE_ID`.
5. In Google Cloud Console, enable the **Custom Search API** and create an API key → `GOOGLE_API_KEY`.
6. Set `SEARCH_PROVIDER=google` in your env.

Because the engine is already scoped to `linkedin.com`, the `site:linkedin.com/in` operator in our queries acts as an extra filter for `/in/` profile pages — both layers complement each other.

## Configuration

| Env var | Purpose | Default |
| --- | --- | --- |
| `AI_PROVIDER` | `auto`, `gemini`, `claude`, or `heuristic` | `auto` |
| `GEMINI_MODEL` | Gemini model (free tier) | `gemini-2.5-flash` |
| `GOOGLE_API_KEY` | Powers **both** Gemini AI and Google CSE search | — |
| `GOOGLE_CSE_ID` | Required for `SEARCH_PROVIDER=google` | — |
| `MONGODB_URI` | MongoDB Atlas connection string | `mongodb://localhost:27017/linkscrapper` |
| `MONGODB_DB` | MongoDB database name | Parsed from URI or `linkscrapper` |
| `ANTHROPIC_API_KEY` | Optional Claude alternative | — |
| `ANTHROPIC_MODEL` | Claude model | `claude-haiku-4-5-20251001` |
| `SEARCH_PROVIDER` | `duckduckgo`, `google`, or `serpapi` | `duckduckgo` |
| `SERPAPI_KEY` | Required for `serpapi` | — |
| `MAX_RESULTS_PER_SEARCH` | Visible candidates analyzed per search batch | `20` |
| `DUCKDUCKGO_SEARCH_DEPTH` | Raw DuckDuckGo results to inspect when finding more | `250` |

## Project layout

```
app.py            Flask app + routes + background job runner
config.py         Env-driven config
models.py         MongoDB repository + data objects
scraper.py        X-ray query builder + DuckDuckGo / SerpAPI clients
ai_analyzer.py    Gemini / Claude integration with heuristic fallback
templates/        Bootstrap 5 UI
static/style.css  Custom theme
```

## Notes on contact info

Most LinkedIn profiles do not expose emails or phones in their public summary.
When a snippet does contain one (rare but it happens — personal sites, GitHub
links, etc.) it is captured into `contact_hints`. The cleanest outreach path
remains a LinkedIn connection request or InMail.

# Linked_Scrapper
