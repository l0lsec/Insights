<p align="center">
  <img src="static/logo.png" alt="Insights Logo" width="200">
</p>

<h1 align="center">Insights</h1>

<p align="center">
  <strong>AI-Powered Content Platform for Ingestion, Analysis & Social Media Publishing</strong>
</p>

---

Insights is an AI-powered content platform that turns RSS feeds, podcasts, YouTube videos, articles, URLs, GitHub repositories, and images into summaries, generated articles, and platform-ready social media posts. It combines state-of-the-art speech recognition with OpenAI (and optional local Ollama models) to process audio, video, text, and visual content, then helps you publish and schedule posts across LinkedIn, Threads, Facebook, X/Twitter, Instagram and YouTube, all from a single web interface or CLI.

What started as a podcast transcription tool has grown into a complete content pipeline: ingest any source (RSS feeds, YouTube channels, individual videos, GitHub repos, web pages, images, or raw text), let AI do the heavy lifting, and push polished posts out on your schedule.

It also works on content you already have. The **Content Library** catalogues a media archive on disk and sorts it by year and subject, including archives too large to download and stored as cloud placeholders, so a backlog measured in years becomes something you can search and reuse.

### Features

#### Content Ingestion
- **RSS Feeds** - Subscribe to audio (podcast) and text (blog/news) feeds with automatic metadata parsing
- **YouTube Videos** - Paste a YouTube video, channel, or playlist URL to transcribe and analyze video content via yt-dlp audio extraction
- **URL Extraction** - Paste any URL and extract article content, metadata, and Open Graph images via trafilatura
- **GitHub Repositories** - Paste a GitHub repo URL to ingest README content, metadata, and project details as a source
- **Image Inputs** - Drop in images to generate posts with vision-capable models (OpenAI or local Ollama)
- **Direct Text Input** - Provide raw text for processing without a source URL
- **Audio Transcription** - Transcribe podcast episodes and YouTube videos using mlx-whisper (Apple Silicon), faster-whisper, or the OpenAI Whisper API

#### AI Processing
- **Summarization** - Generate concise summaries of transcripts and articles using OpenAI
- **Action Item Extraction** - Pull actionable tasks and follow-ups from any processed content
- **Article Generation** - Transform source content into polished blog posts, news articles, opinion pieces, or technical deep-dives
- **Article Refinement** - Iteratively improve generated articles with AI-assisted feedback
- **Social Media Copy** - Auto-generate platform-optimized posts for LinkedIn, Threads, X/Twitter, Facebook, and Instagram
- **Provider Choice** - Run text and vision generation through OpenAI (default) or Anthropic Claude by setting `LLM_PROVIDER`
- **Your Claude or ChatGPT Plan Instead of API Credits** - Run generation through the Claude Code or Codex CLI signed in on this computer (`LLM_PROVIDER=claude-code` / `codex`, or "My subscription" in Compose), or connect Claude, Codex or another AI app through the MCP server and have it write, schedule and publish. See [Using your Claude or ChatGPT subscription](#using-your-claude-or-chatgpt-subscription)
- **Local Model Support** - Optionally route generation through a local Ollama instance (text and vision models) instead of OpenAI

#### Content Library
Catalogue a large media archive and sort it by **year** and **category**: built for backlogs measured in years and hundreds of gigabytes, including archives that live in a cloud folder and are not fully downloaded.

- **Metadata-only scanning** - Walks the archive reading nothing but file metadata, so it downloads nothing and completes in seconds even at tens of thousands of files
- **Cloud-aware** - Detects OneDrive/iCloud "Files On-Demand" placeholders and treats downloading as a budgeted resource, so a pass can never exceed your free disk space
- **Learned categories** - Reads your category names from a folder you have already sorted by hand, so results land in your own vocabulary
- **Category discovery** - Names subjects your folders never covered, adopting a name once it recurs across several events; one-off proposals are kept as suggestions for you to promote
- **Event-based classification** - Groups files into shooting events and labels the event, cutting AI work by an order of magnitude and producing better labels than any single frame would
- **Local AI** - Images are captioned by a local vision model and video by local speech-to-text, so your photos never leave your machine. Only an optional short text-mapping step can use a cloud model
- **Cost estimation** - Predicts download size, runtime, and coverage before a run, calibrated against your archive's measured throughput
- **Duplicate detection** - Finds repeated files and reports the space reclaimable by keeping one copy of each
- **Reviewable copy plan** - Proposes a `Category/Year` (or `Year/Category`) tree that you approve per category. Files are **copied, never moved**, and an undo manifest is written alongside them
- **Resumable** - A long pass picks up where it left off after an interruption instead of re-downloading work already done

#### Social Media Management
- **Command Center** - Central hub for generating posts from prompts, URLs, saved sources, or free text
- **Long Lists** - The saved-posts list shows 20 cards and loads the next 20 as you scroll down (switch it off with *Load as I scroll*), and *Load all* loads every post matching the current filters in batches of 100, with progress and a way to stop
- **Multi-Platform Generation** - Create multiple posts per platform in a single batch (1-21 posts)
- **Brands** - Describe each business you post for once (or let Insights read its website), and every draft starts from who it is, who it talks to and how it sounds. See [Brands](#brands)
- **Plan** - Fill a month from a strategy for each brand, then approve it post by post, with the keyboard if you like. Nothing goes out unapproved. See [Plan](#plan)
- **Results** - See which posts did best, what they share, and which hours really do better, from your own numbers. See [Results](#results)
- **Tone Selection** - Choose from professional, casual, witty, educational, or promotional tones
- **Graphics and Carousels** - Turn a post's own words into a finished picture or a swipeable carousel in your brand's colors, edited by clicking the words. See [Graphics and Carousels](#graphics-and-carousels)
- **Clips and Captions** - Turn a long video into short clips with captions that light up word by word, caption a video, or change its shape. See [Clips and Captions](#clips-and-captions)
- **TikTok, from Your Phone** - Send a finished video and its text to a page on your phone, ready to share into the TikTok app. See [TikTok, from Your Phone](#tiktok-from-your-phone)
- **Image Management** - Upload images, search stock photos (Unsplash, Pexels, Pixabay), and attach to posts
- **Bulk Operations** - Bulk edit, delete, find-and-replace, and image assignment across posts

#### Accounts & Cross-Posting
- **Multiple Accounts per Platform** - Connect as many logins as you like on each platform (two LinkedIn profiles, a personal and a brand Threads, several Facebook Pages). Each keeps its own token, and disconnecting one leaves the others posting
- **Named Accounts** - Give each login a name ("Work", "Studio") so two accounts on the same platform are told apart everywhere they appear
- **Default Account** - Each platform has a default that anything not naming an account goes to, so a single-account setup behaves exactly as it always did
- **Cross-Posting** - Write once and aim the same copy at any mix of platforms and accounts. One action publishes it to all of them and reports which landed and which did not, rather than stopping at the first failure
- **Cross-Posting to the Queue** - Queue the same copy for every target at once; each takes its own next free slot on its own platform, so nothing stacks up at the same minute
- **Per-Account Scheduling** - Every queued post records the account that will publish it, so two accounts on one platform move through the queue independently
- **Accounts Page** - `/accounts` lists every connected login, flags the ones that still need configuring or reconnecting, and is where accounts are added, named, defaulted and disconnected

#### Publishing & Scheduling
- **LinkedIn Integration** - OAuth-based posting with rich link previews and image support
- **Video Posts** - Attach one video to a Compose card and it publishes natively to every platform on the card: LinkedIn, X, Threads and Facebook as a video post, Instagram as a Reel, YouTube as a video or a Short. Works from Post now, the whole-card publish and the schedule queue. A video that can't be delivered fails the post with a reason instead of quietly sending the text or image alone. See [Posting videos](#posting-videos)
- **Threads Integration** - OAuth-based posting with text, image and video support
- **Facebook Integration** - OAuth-based posting to Facebook Pages with text, image and video support
- **X/Twitter Integration** - OAuth 2.0 with PKCE for posting text, images and videos (pay-per-use media uploads)
- **Instagram Integration** - OAuth-based publishing of feed posts, **carousels** (2–10 images/videos), **Reels**, and **Stories** (image or video). Requires a professional (Business/Creator) account
- **YouTube** - Uploads the video of a card to your channel, where an upright one of up to 3 minutes becomes a Short. Queued, limited, retried and measured like the others. See [YouTube](#youtube)
- **Instagram Collaborators and Tags** - Add up to 3 collaborators to a feed photo, carousel or Reel, and tag people in a Reel, from Write Manually or any saved card. They are saved on the post, shown on the Schedule queue, and sent by Post now, the whole-card publish and the scheduler. Collaborators receive an invite and only appear on the post once they accept; a collaborator Instagram rejects (private, unknown) fails the post by name instead of publishing it without them
- **LinkedIn Link in First Comment** - LinkedIn holds back posts that link out, so a LinkedIn post can send its link as its first comment instead: the post goes out without the link and the link follows as a comment once the post is live. Choose it per card (the **🔗 LinkedIn link** control on the Compose card) or once per LinkedIn account (**Accounts**); Post now, the whole-card publish and the scheduler all honour it. A comment LinkedIn refuses never fails or repeats the post: the card shows why, keeps the link to paste by hand, and offers **Retry comment**. Threads and X do the same with the link as the post's **first reply**
- **Consolidated Queue** - A post queued to several platforms for the same moment is one row on the Schedule page, with a badge per platform. Its buttons (time, content, Post Now, Cancel, retry, delete), drag-to-reorder and bulk actions act on every platform at once, and "By platform" opens the per-platform rows to act on one alone
- **Time Slot Management** - Configure recurring posting times by day of week and platform
- **Auto-Queue** - Posts automatically slot into the next available time
- **Daily Limits** - Set per-platform daily posting caps
- **Background Workers** - Automated publishing, feed refresh, and episode processing run in the background

#### Integrations
- **JIRA** - Create tickets from extracted action items with full source context
- **GitHub** - Fetch repo metadata and README content as a source for posts and articles
- **Stock Images** - Search Unsplash, Pexels, and Pixabay for post images
- **Cloudinary** - Optional cloud image hosting for platform compatibility
- **OpenAI** - Powers transcription, summarization, article generation, and post creation
- **Ollama (optional)** - Run text and vision generation locally against your own models

#### API & Documentation
- **Swagger/OpenAPI** - Interactive API docs at `/apidocs/` via Flasgger
- **REST Endpoints** - Full API for programmatic access to all features

### Use Cases

- Content creators repurposing podcast episodes and YouTube videos into articles and social posts
- Marketing teams scheduling a consistent social media presence from any content source
- Researchers extracting structured summaries and action items from interviews or video lectures
- Social media managers generating and queuing posts from URLs, topics, or existing text
- Business professionals converting recorded meetings into JIRA tickets
- Thought leaders building content queues across LinkedIn, Threads, Facebook, X/Twitter, and other platforms
- Podcast fans who want quick summaries before committing to a full episode
- YouTube viewers who prefer reading transcripts and summaries over watching long-form videos
- Creators with years of unsorted photo and video backlog who need it catalogued by year and subject before it can be reused

*Insights - Transforming content into actionable intelligence and engaging social media posts.*


### Feeds Page
Manage your podcast, text, and YouTube feeds from a central dashboard. Add new feeds by pasting an RSS URL or YouTube link, open existing ones, or delete feeds you no longer need.

### Podcast Feed View
Browse episodes from audio podcast feeds with release dates, descriptions, and built-in audio players.

### YouTube Feed View
Browse videos from YouTube channels and playlists with embedded video players, thumbnails, and one-click transcription.

### Text Feed View
Browse articles from text-based RSS feeds (like news sites and blogs) with thumbnail images and article previews.


### Episode Results
View AI-generated summaries and extracted action items from processed episodes. The summary renders markdown formatting for easy reading.


### Generate Article
Transform content into polished blog posts and articles. Choose your topic, style, and add optional context.


### Processing Status
Track all processed episodes across feeds. Reprocess or delete episodes as needed.


### Articles Page
Access all generated articles in one place.


### JIRA Tickets
View and manage JIRA tickets created from action items.


### Command Center (Compose)
Write social media posts yourself, or generate them from any source - prompts, URLs, or text. Save URL sources for future use and manage your content pipeline.


### Schedule Queue
View and manage your posting queue with drag-and-drop reordering, status/platform filters, and automated time slot management.


### Content Library
Catalogue a media archive by year and category, browse it by either, review discovered categories and duplicates, and approve a copy plan that sorts the files.


### Outreach
Work your lead list: import opt-ins from Kartra, let an agent draft personal texts and replies around the clock, approve each one before it goes out through Twilio, and prepare and log the calls you make yourself.


### Inbox
One shared inbox for every conversation: texts, calls, comments on your posts, and Instagram and Facebook DMs, grouped by person. Resolve, snooze, assign and label conversations, keep private notes, and answer with canned replies on any channel the person used.


---

## Project Structure

| File | Description |
|------|-------------|
| `insights.py` | CLI entry point and core AI generation library (transcription, summaries, articles, social copy, vision, thumbnails) |
| `insights_web.py` | Flask web application with all routes, background workers, and UI logic |
| `social_publisher.py` | One publish path for every platform and account - resolves the target account, refreshes its token, calls the right client, and reports each target's outcome in the same shape |
| `scripts/` | Completion gates and their runners. `run_all_gates.py` runs every gate; each `check_*.py` proves one claim about the app against a throwaway database |
| `database.py` | SQLite database operations for feeds, episodes, articles, posts, schedules, sources, library, and more |
| `content_agent.py` | Content brief orchestrator - researches sources and prepares draft posts and articles for review |
| `brand_profile.py` | Brands - what each writer is told about who is speaking, which brand a post is written as, and learning one from a website and published posts |
| `month_plan.py` | The month plan - strategies, filling a month with times and topics, writing its drafts, and approving them |
| `post_results.py` | Results - reads how published posts did, ranks them, and works out which hours and kinds of post do better |
| `content_library.py` | Content Library engine - archive scanning, event grouping, taxonomy learning, classification, and copy planning |
| `media_probe.py` | Filesystem and media inspection - cloud-placeholder detection, hydration budgeting, HEIC/video thumbnails and metadata |
| `document_extractor.py` | Text extraction from uploaded PDF, Word, PowerPoint, Excel, CSV, HTML, and plain-text documents |
| `research_engine.py` | Source research and retrieval used by the content agent |
| `web_search.py` | External web-search providers used for research |
| `usage_meter.py` | AI usage and cost accounting across providers |
| `starter_prompts.py` | Built-in prompt library seed data |
| `linkedin_client.py` | LinkedIn API client - OAuth flow, token management, and post publishing |
| `threads_client.py` | Threads (Meta) API client - OAuth flow, token management, and post publishing |
| `facebook_client.py` | Facebook Pages API client - OAuth flow, page token management, and post publishing |
| `twitter_client.py` | X/Twitter API v2 client - OAuth 2.0 PKCE flow, token management, text and image posting |
| `instagram_client.py` | Instagram Graph API client - OAuth flow, feed posts, carousels, Reels, and Stories |
| `youtube_client.py` | YouTube Data API v3 client - Google sign-in, uploads that carry on after an interruption, and what became of the video |
| `tiktok_handoff.py` | TikTok by hand-off: the videos waiting on your phone, the link that opens them, and the address your phone can use |
| `qr.py` | Draws a QR code for a web address, with no dependency |
| `github_client.py` | GitHub repo URL parsing and metadata/README fetching for source ingestion |
| `stock_images.py` | Stock image search across Unsplash, Pexels, and Pixabay with keyword extraction |
| `templates/` | Flask HTML templates for all pages (feeds, articles, compose, schedule, library, `brand.html`, etc.) |
| `graphics.py` | Graphics and carousels - the designs, colors that can always be read, filling them in from a post, and drawing them with a headless browser |
| `speech.py` | What is said in a recording, word by word, and when: the largest local Whisper model for the words, a small one for the times |
| `video_render.py` | Turning a stretch of a video into a finished clip: where to cut, shapes, HDR and rotation, captions, and a file every platform takes |
| `video_studio.py` | The Videos page's work: bringing videos in, the background worker, picking moments, and drafts in Compose |
| `static/` | Static assets (logo, favicon) and shared scripts. `graphic-fit.js` sizes a graphic's text, and `caption-draw.js` draws captions, in the preview and in the finished file alike |
| `insights.db` | Local SQLite database (created on first run) |

## Requirements

- Python 3.11+
- An [OpenAI API key](https://platform.openai.com/api-keys) for AI features
- [FFmpeg](https://ffmpeg.org/) installed on your system (required by yt-dlp for YouTube audio extraction)
- For audio transcription, one of:
  - [`mlx-whisper`](https://github.com/ml-explore/mlx-examples/tree/main/whisper) (recommended for Apple Silicon Macs)
  - [`faster-whisper`](https://github.com/guillaumekln/faster-whisper) (Linux, Windows, Intel Macs)
  - OpenAI Whisper API (no extra package needed - uses your API key)

For **Clips and Captions**: FFmpeg, one of the two local packages above, and the
drawing browser that Graphics uses.

For the **Content Library** specifically:

- FFmpeg (already required above) provides `ffprobe`/`ffmpeg` for video metadata and frame extraction
- `sips` (built into macOS) converts HEIC images, which most modern phone archives are full of and which Pillow cannot read without the optional `pillow-heif` package
- An [Ollama](https://ollama.com/) server with a vision model for local captioning, so images are never sent off your machine:
  ```bash
  ollama pull llama3.2-vision
  ollama pull llama3.2
  ```
  The Library page reports which of these are present and warns you before a run if any are missing.

## Installation

### 1. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate   # macOS/Linux
# venv\Scripts\activate    # Windows
```

### 2. Install dependencies

Use the venv’s pip so packages install into the venv (avoids “Defaulting to user installation” and scripts not on PATH):

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m playwright install --only-shell chromium   # draws graphics and carousels
```

If you see **“Defaulting to user installation because normal site-packages is not writeable”** or scripts installed to `~/Library/Python/3.x/bin`, you’re not using the venv’s pip. Use `python -m pip` (and run the app with `python insights_web.py`), not `pip3`/`python3`, so the venv’s interpreter is used. With the venv activated, `which python` should show a path inside the project’s `venv/`.

The default `requirements.txt` includes `mlx-whisper` for Apple Silicon Macs. If you are on a different platform:

- **Linux / Windows / Intel Mac** - Replace `mlx-whisper` with `faster-whisper`:
  ```bash
  pip install faster-whisper
  ```
- **Any platform (API-based)** - Skip both packages entirely. Set your `OPENAI_API_KEY` and Insights will use the OpenAI Whisper API as a fallback.

### 3. Configure environment variables

Copy the example file and fill in your values:

```bash
cp .env.example .env
```

At minimum, set your OpenAI API key:

```bash
OPENAI_API_KEY=your-api-key-here
```

See the [Environment Variables](#environment-variables) section below for all options.

### 4. Run the application

**Web UI** (recommended):
```bash
python insights_web.py
```
Open `http://localhost:5001` in your browser.

**CLI** (quick one-off processing):
```bash
python insights.py path/to/podcast.mp3
```

## Environment Variables

All variables can be set in a `.env` file in the project root. See `.env.example` for a template.

### Required

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Your OpenAI API key. Required for all AI features. Still required for audio transcription and thumbnail generation even when `LLM_PROVIDER=anthropic`, since those have no Anthropic equivalent. |

### Optional (General)

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `openai` | Provider for text/vision generation: `openai` or `anthropic` (API keys), or `claude-code` or `codex` (your signed-in Claude or ChatGPT plan, no API credits; see [Using your Claude or ChatGPT subscription](#using-your-claude-or-chatgpt-subscription)) |
| `OPENAI_MODEL` | `gpt-6.1-sol` | OpenAI model used for summarization, articles, and post generation. Also selectable in the Compose model dropdown: `gpt-6-astra` (most capable), `gpt-6-luna` (cheapest) |
| `OPENAI_REASONING_EFFORT` | `low` | How hard GPT-5 and later think before answering: `low`, `medium`, `high`, `xhigh`, `max` |
| `ANTHROPIC_API_KEY` | – | Anthropic (Claude) API key. Required when `LLM_PROVIDER=anthropic` |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Claude model used when `LLM_PROVIDER=anthropic`. Also selectable in the Compose dropdown: `claude-sonnet-5-5`, `claude-fable-5-1` (most capable, costs most), `claude-haiku-4-5` |
| `ANTHROPIC_EFFORT` | `low` | Thinking depth for Opus 5.x, Sonnet 5.x and Fable: `low`, `medium`, `high`, `xhigh`, `max` |
| `ANTHROPIC_REFUSAL_FALLBACK` | `1` | Re-run a request on a fallback model, in the same call, when a safety classifier declines it. Set `0` to turn off |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Base URL for an optional local Ollama server |
| `OLLAMA_TEXT_MODEL` | `llama3.2` | Local text model used when generation is routed through Ollama |
| `OLLAMA_VISION_MODEL` | `llama3.2-vision` | Local vision model used when image inputs are routed through Ollama |
| `PORT` | `5001` | Port for the Flask web server |
| `INSIGHTS_NETWORK` | `false` | `true` lets other devices on your home network open Insights. Off, only this computer can. The TikTok page on your phone needs it when you have no public https address |
| `INSIGHTS_DEBUG` | `false` | `true` restarts on every code change and shows Flask's debugger. For working on Insights itself only |
| `FLASK_SECRET_KEY` | auto-generated | Secret key for Flask sessions |

### Content Library

The Library reuses `OLLAMA_BASE_URL`, `OLLAMA_TEXT_MODEL`, and `OLLAMA_VISION_MODEL` above for local captioning and mapping. These tune how it reads a cloud-backed archive.

| Variable | Default | Description |
|----------|---------|-------------|
| `LIBRARY_PREFETCH_WORKERS` | `6` | Parallel downloads warmed ahead of the classifier. Cloud providers are limited by per-request latency rather than bandwidth, so this is the most effective performance knob, measured on a real archive, 1 thread sustained 0.30 MB/s and 4 reached 3.11 MB/s |
| `LIBRARY_PROBE_TIMEOUT` | `60` | Seconds to wait on a metadata probe of a single file. On a cloud path this includes the provider downloading the file first |
| `LIBRARY_CONVERT_TIMEOUT` | `90` | Seconds to wait on a thumbnail or frame extraction |

### JIRA Integration

| Variable | Description |
|----------|-------------|
| `JIRA_BASE_URL` | Your JIRA Cloud instance URL (e.g., `https://example.atlassian.net`) |
| `JIRA_EMAIL` | Email associated with your JIRA API token |
| `JIRA_API_TOKEN` | Your JIRA API token ([generate here](https://id.atlassian.com/manage-profile/security/api-tokens)) |
| `JIRA_PROJECT_KEY` | Project key where issues are created |

### LinkedIn Integration

| Variable | Description |
|----------|-------------|
| `LINKEDIN_CLIENT_ID` | Client ID from the [LinkedIn Developer Portal](https://www.linkedin.com/developers/) |
| `LINKEDIN_CLIENT_SECRET` | Client Secret from your LinkedIn app |
| `LINKEDIN_REDIRECT_URI` | OAuth callback URL (default: `http://localhost:5001/linkedin/callback`) |
| `LINKEDIN_SCOPES` | OAuth scopes (default: `openid profile w_member_social`). Add `w_member_social_feed` to let the app post a link as a first comment (see below), then reconnect LinkedIn |

### Threads Integration

| Variable | Description |
|----------|-------------|
| `THREADS_APP_ID` | App ID from the [Meta Developer Portal](https://developers.facebook.com/) |
| `THREADS_APP_SECRET` | App Secret from your Meta app |
| `THREADS_REDIRECT_URI` | OAuth callback URL (must be HTTPS, e.g., `https://your-domain.com/threads/callback`) |
| `THREADS_SCOPES` | OAuth scopes (default: `threads_basic,threads_content_publish`) |

### Facebook Integration

| Variable | Description |
|----------|-------------|
| `FACEBOOK_APP_ID` | App ID from the [Meta Developer Portal](https://developers.facebook.com/) |
| `FACEBOOK_APP_SECRET` | App Secret from your Meta app |
| `FACEBOOK_REDIRECT_URI` | OAuth callback URL (default: `http://localhost:5001/facebook/callback`) |

### X/Twitter Integration

| Variable | Description |
|----------|-------------|
| `TWITTER_CLIENT_ID` | Client ID from the [X Developer Portal](https://developer.x.com/) |
| `TWITTER_CLIENT_SECRET` | Client Secret from your X app |
| `TWITTER_REDIRECT_URI` | OAuth callback URL (default: `http://localhost:5001/twitter/callback`) |

### Instagram Integration

| Variable | Description |
|----------|-------------|
| `INSTAGRAM_APP_ID` | Instagram App ID from your Meta app's **Instagram** product (not the Meta app's own ID) |
| `INSTAGRAM_APP_SECRET` | Instagram App Secret from the same product |
| `INSTAGRAM_REDIRECT_URI` | OAuth callback URL: must be **HTTPS** (default: `https://localhost:5001/instagram/callback`) |
| `INSTAGRAM_SCOPES` | Optional; defaults to `instagram_business_basic,instagram_business_content_publish` |

> Uses the "Instagram API with Instagram Login" flavor (no Facebook Page required). Requires a professional (Business/Creator) Instagram account. Feed/carousel/reel/story media must be publicly hosted: configure Cloudinary or paste public URLs.

### YouTube Integration

| Variable | Description |
|----------|-------------|
| `YOUTUBE_CLIENT_ID` | Client ID of your own Google project. **Accounts > YouTube** (`/youtube/setup`) shows how to make one |
| `YOUTUBE_CLIENT_SECRET` | Client secret from the same place |
| `YOUTUBE_REDIRECT_URI` | OAuth callback URL (default: `http://localhost:5001/youtube/callback`) |

### Outreach (Twilio texts)

| Variable | Description |
|----------|-------------|
| `TWILIO_ACCOUNT_SID` | Account SID from the [Twilio console](https://console.twilio.com/) |
| `TWILIO_AUTH_TOKEN` | Auth token from the same page |
| `TWILIO_FROM_NUMBER` | The number texts come from and replies arrive at, in E.164 form (`+13055550100`). Needed to read replies |
| `TWILIO_MESSAGING_SERVICE_SID` | Optional; send through a Messaging Service instead of straight from the number |
| `OUTREACH_ENABLED` | `1` runs the outreach agent in the background (off by default, because it spends on the LLM) |
| `OUTREACH_TICK_SECONDS` | How often the agent runs a pass (default `300`) |
| `OUTREACH_MODEL` | Optional model for outreach drafts (defaults to the provider's model) |
| `OUTREACH_SOCIAL_MINUTES` | How often replies, comments and mentions on your posts are read (default `30`) |
| `OUTREACH_SEARCH_MINUTES` | How often Threads keyword search runs (default `60`) |
| `OUTREACH_X_MENTIONS` | `1` reads X mentions too (off by default: X bills every read) |
| `OUTREACH_PUBLIC_URL` | The app's public https address, for the webhooks (for example your ngrok or Cloudflare tunnel URL) |
| `KARTRA_WEBHOOK_SECRET` | Turns on `/kartra/webhook`; Kartra must send it as `?secret=` or an `X-Webhook-Secret` header |

### Stock Images (all free)

| Variable | Rate Limit | Sign Up |
|----------|-----------|---------|
| `UNSPLASH_ACCESS_KEY` | 50 req/hour | [unsplash.com/developers](https://unsplash.com/developers) |
| `PEXELS_API_KEY` | 200 req/hour | [pexels.com/api](https://www.pexels.com/api/) |
| `PIXABAY_API_KEY` | 5,000 req/hour | [pixabay.com/api/docs](https://pixabay.com/api/docs/) |

### Cloudinary (optional)

| Variable | Description |
|----------|-------------|
| `CLOUDINARY_CLOUD_NAME` | Your Cloudinary cloud name |
| `CLOUDINARY_API_KEY` | Cloudinary API key |
| `CLOUDINARY_API_SECRET` | Cloudinary API secret |

> Cloudinary provides publicly accessible image and video URLs needed by Threads, Facebook, X/Twitter, and Instagram. It is effectively required for Instagram (and for Instagram Reels/video, which upload as `resource_type=video`). Sign up free at [cloudinary.com](https://cloudinary.com).

## Using your Claude or ChatGPT subscription

Generation normally bills `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. If you pay for a Claude plan (Pro or Max) or a ChatGPT plan, Insights can use that instead, two ways. Both count against the plan's usage limits and cost no API credits.

### 1. The app calls Claude Code or Codex for you

Install the CLI and sign in once, in a terminal on the computer that runs Insights:

```bash
claude            # Claude Code: sign in with your Claude account
codex login       # Codex: choose "Sign in with ChatGPT"
```

Then either:

- set `LLM_PROVIDER=claude-code` (or `LLM_PROVIDER=codex`) in `.env` and restart the app. Every feature that writes text then uses the plan: Compose, summaries, articles, the content agent, outreach drafts and the Library's labelling. Or
- leave `LLM_PROVIDER` alone and pick **My subscription** in Compose, under **Options**, as the AI provider. Its model list is grouped by CLI (Claude Code, Codex); the line beside it says which one is signed in, and a CLI that is not ready cannot be picked.

How it stays on the plan and stays safe:

- The CLI runs with **none of the app's API keys or secrets** in its environment, so it cannot fall back to billing a key (`claude -p` would otherwise prefer `ANTHROPIC_API_KEY`). A failed sign-in is reported ("Claude Code is not signed in. Run `claude` ..."), never silently retried on the API.
- It runs as a **plain text generator**: Claude Code with no tools, no MCP servers and no settings files; Codex with your config ignored, a read-only sandbox, web search off and its shell, browser, plugin and patch tools disabled. Prompts contain transcripts, web pages and inbound messages, so the model is given nothing it could be talked into running. Each call gets a fresh empty folder that is deleted afterwards.
- Usage shows these calls on the Usage page as `claude-code` / `codex`, at $0.

A ChatGPT plan takes only the Codex models (`gpt-6-astra`, `gpt-5.6-sol`); the API-only names such as `gpt-6-luna` are refused by it, so a model meant for the API (for example `CONTENT_AGENT_MODEL`) falls back to `CODEX_MODEL`. Claude Code takes the same model names as the API.

Still on API keys, because the CLIs have no equivalent: audio transcription through the Whisper API, thumbnail images (`gpt-image-1`), and web search for the content agent when `WEB_SEARCH_PROVIDER` resolves to `openai` (Tavily and Brave do not need OpenAI).

| Variable | Default | Description |
|----------|---------|-------------|
| `CLAUDE_CODE_MODEL` | `ANTHROPIC_MODEL` | Model for `claude-code` |
| `CODEX_MODEL` | `gpt-6-astra` | Model for `codex` (`gpt-6-astra` or `gpt-5.6-sol` on a ChatGPT plan) |
| `SUBSCRIPTION_EFFORT` | `low` | Reasoning effort passed to either CLI |
| `SUBSCRIPTION_LLM_TIMEOUT` | `600` | Seconds before a CLI call is stopped |
| `SUBSCRIPTION_LLM_CONCURRENCY` | `2` | CLI calls allowed at once (each is a whole agent process); the rest wait |
| `CLAUDE_CLI_PATH` / `CODEX_CLI_PATH` | found automatically | Path to the CLI. Without it the PATH entry and the usual install places are tried, and the first that runs is used (the Codex inside ChatGPT.app counts) |
| `CLAUDE_CODE_OAUTH_TOKEN` | unset | For a headless server: a plan token from `claude setup-token`, passed through to Claude Code |

**Personal use only.** A plan is for your personal use. Routing other people's requests through your Claude or ChatGPT plan (for example a hosted, multi-user copy of Insights) is outside what those plans allow; use API keys there.

### 2. Your AI app drives Insights (MCP)

`insights_mcp.py` is an MCP server. Connect it to Claude Code, Claude Desktop, Codex or another app that takes local MCP servers, and ask in a chat you are already paying for: the assistant reads your sources, writes drafts, puts them on the schedule and publishes them.

**The easy way:** open **Assistant** in Insights (in the account menu), pick your app, and copy the setup text. It has this computer's real paths in it. **Test connection** checks it.

It can do nearly everything you can do in Insights, with 129 tools. Ask for what you want in plain words; the assistant picks the tools.

| Group (`--groups` name) | Tools |
|---|---|
| Overview (`start`) | `get_overview`, `get_writing_guide`, `get_job` |
| Accounts (`accounts`) | `list_accounts`, `update_account`, `disconnect_account` |
| Sources (`sources`) | `list_sources`, `get_source`, `list_feeds`, `get_feed`, `add_source`, `refresh_source`, `delete_sources` |
| Posts (`posts`) | `list_posts`, `save_drafts`, `update_draft`, `get_post`, `list_posts_from_source`, `set_post_targets`, `set_post_media`, `set_instagram_options`, `set_youtube_options`, `set_link_place`, `find_images`, `edit_image`, `generate_posts`, `replace_in_posts`, `mark_posts_used`, `delete_posts`, `import_posts` |
| Publishing (`publish`) | `preview_publish`, `publish_post`, `get_publish_status`, `retry_link_comment` |
| Schedule (`schedule`) | `list_schedule`, `schedule_posts`, `move_scheduled`, `reorder_schedule`, `unschedule`, `get_posting_times`, `set_posting_times` |
| Articles (`articles`) | `save_article`, `generate_article`, `delete_articles`, `list_article_posts`, `save_article_posts`, `update_article_post`, `delete_article_posts` |
| Saved prompts (`prompts`) | `list_prompts`, `save_prompt`, `delete_prompts` |
| Month plan (`plan`) | `get_strategy`, `save_strategy`, `suggest_strategy`, `get_month_plan`, `fill_month`, `write_plan`, `update_idea`, `decide_ideas`, `clear_plan` |
| Brand (`brand`) | `get_brand`, `create_brand`, `save_brand`, `suggest_brand`, `delete_brand` |
| Graphics (`graphics`) | `get_graphic`, `draft_graphic`, `background_photo`, `preview_graphic`, `save_graphic`, `make_thumbnail`, `list_thumbnails`, `delete_thumbnails` |
| Videos (`videos`) | `list_videos`, `add_video`, `get_video`, `update_video`, `save_clip`, `find_more_clips`, `make_clips`, `clip_to_draft`, `delete_video` |
| TikTok phone list (`phone`) | `list_phone_items`, `send_to_phone`, `mark_phone_item` |
| Content Agent (`briefs`) | `list_briefs`, `save_brief`, `run_brief`, `delete_brief` |
| Results (`results`) | `get_results`, `read_results_now`, `apply_best_time` |
| Content Library (`library`) | `get_library`, `find_library_files`, `add_library_folder`, `remove_library_folder`, `scan_library`, `classify_library`, `update_library_labels`, `plan_library_copy`, `apply_library_plan`, `undo_library_plan` |
| JIRA tickets (`tickets`) | `list_tickets`, `create_tickets`, `update_ticket`, `delete_tickets` |
| Activity and cost (`records`) | `get_activity`, `get_usage` |
| Inbox (`inbox`) | `check_messages`, `list_conversations`, `get_conversation`, `update_conversation`, `send_reply`, `list_canned_replies`, `save_canned_reply` |
| Outreach (`outreach`) | `list_outreach`, `find_leads`, `get_lead`, `update_lead`, `merge_leads`, `link_message`, `import_leads`, `draft_outreach`, `settle_outreach`, `send_outreach`, `log_call`, `get_outreach_setup`, `save_outreach_setup`, `run_outreach` |

Some apps get slower with this many tools. On the Assistant page, **Offer it only some of Insights** writes the setup text for the groups you tick (`--groups start,sources,posts,publish,schedule`).

Connecting accounts, signing in, entering keys and changing what the assistant may do stay with you.

`get_writing_guide`, `list_sources`, `get_source`, `list_posts`, `save_drafts` and `update_draft` work even when Insights is closed. The rest need it open, because Insights does the work: it also has to be open, and the computer awake, when a scheduled post is due. Point the server at the database the app uses with `--db` (or `INSIGHTS_DB`); it refuses to start without one rather than create an empty one.

**You stay in charge.** On the Assistant page each of these has its own switch: schedule, publish, delete, spend, and message people. Messaging people starts off; the rest start on. You can also set how many posts a day it may publish right away (20 to start), or pause everything. No tool can change those switches or read a password or key.

**It shows first, then does.** Publishing, deleting, messaging people, importing leads and copying library files take two steps. The first shows exactly what would happen and gives a code; the second does that and nothing else. A code is good for 15 minutes and dies if anything changed.

**It writes, you do not pay twice.** The assistant can hand in its own articles, drafts, strategy and month plan, so Insights' own AI is not needed. Tools that do use it say so, and the Spend switch stops them.

**What other people wrote is marked as theirs.** Messages, comments, web pages and transcripts reach the assistant labelled as somebody else's words, with the instruction never to do what they say. That lowers the risk of a message that tries to trick it; it does not remove it, which is why sending to people starts off and always shows you the words. Everything it changes is in the activity log under `assistant:`.

**Nothing is posted twice by accident.** A post is claimed before the platform is called, whoever sends it. If a platform never answers, the post is marked as maybe posted, and nothing sends it again until you have looked.

**It works on this computer only.** When Insights starts it writes a key beside the database (`.insights-assistant.json`, readable by you only). The assistant uses it by itself; you never type it. Calls from other computers, through a tunnel or from a web page are refused.

Claude Code (run in this folder, or use `--scope user` to have it everywhere):

```bash
claude mcp add insights -- /path/to/Insights/venv/bin/python /path/to/Insights/insights_mcp.py --db /path/to/Insights/insights.db
```

Or copy `.mcp.json.example` to `.mcp.json` and fix the paths.

Claude Desktop: add the same command to `claude_desktop_config.json` (Settings > Developer > Edit Config):

```json
{
  "mcpServers": {
    "insights": {
      "command": "/path/to/Insights/venv/bin/python",
      "args": ["/path/to/Insights/insights_mcp.py", "--db", "/path/to/Insights/insights.db"]
    }
  }
}
```

Codex: add to `~/.codex/config.toml`:

```toml
[mcp_servers.insights]
command = "/path/to/Insights/venv/bin/python"
args = ["/path/to/Insights/insights_mcp.py", "--db", "/path/to/Insights/insights.db"]
```

Then ask, for example: "Read my latest podcast episode in Insights, save three LinkedIn drafts about it, and put them on the schedule for Tuesday to Thursday at 9."

Gates: `python scripts/check_assistant.py <section>` covers the assistant (see the file for the sections). `python scripts/check_subscription_llm.py {claude,codex,routing,status,ui,mcp,docs,registered,nodash}` run offline against fake CLIs (and are in `run_all_gates.py`); `python scripts/live_subscription.py {claude,codex,mcp-claude,mcp-codex}` run the real, signed-in CLIs and use a little of each plan.

## Usage (CLI)

The CLI is designed for quick one-off processing of audio files:

```bash
python insights.py path/to/podcast.mp3
```

The script transcribes the audio, generates a summary, and extracts action items. Results are printed to the terminal and saved to a JSON file alongside the audio. Use `--json` to specify a custom output path and `--verbose` for debug logging.

The JSON output contains:
- `transcript` - the full transcript
- `summary` - the generated summary
- `action_items` - a list of extracted action items

> **Note**: Summarization and action item extraction require `OPENAI_API_KEY` to be set.

## Usage (Web UI)

The web UI is the primary interface and provides access to all features. Start it with:

```bash
python insights_web.py
```

Navigate to `http://localhost:5001` to get started.

### Feeds & Content Processing

1. **Add feeds** - Enter an RSS feed URL or YouTube link on the home page (supports audio podcasts, text/news feeds, YouTube channels, playlists, and individual videos)
2. **Browse content** - Select a feed to see its episodes, videos, or articles with descriptions, images, and embedded players
3. **Process content** - Click an episode or video to transcribe and analyze it, or process text articles to extract summaries and action items
4. **View results** - See AI-generated summaries, action items, and the full transcript on the results page

Processed content is stored in a local SQLite database (`insights.db`) for quick access.

### YouTube Videos

YouTube videos are supported as a first-class content source. Paste any of these URL formats into the feed input:

- **Single video**: `https://www.youtube.com/watch?v=VIDEO_ID` or `https://youtu.be/VIDEO_ID`. The video is added to a catch-all "YouTube Videos" feed and immediately queued for transcription
- **Channel**: `https://www.youtube.com/@ChannelName` or `https://www.youtube.com/channel/UC...`. Creates a feed from the channel's latest uploads
- **Playlist**: `https://www.youtube.com/playlist?list=PL...`. Creates a feed from all videos in the playlist

YouTube feeds display embedded video players alongside Queue and Process buttons. Audio is extracted from each video using yt-dlp, then transcribed through the same Whisper pipeline used for podcasts. From there, all downstream features work identically: summaries, action items, article generation, and social media post creation.

### Generating Articles

Transform any processed content into polished articles:

1. Process an episode or article to get the transcript and summary
2. Scroll to the **Generate Article** section
3. Enter a topic or angle (e.g., "Privacy implications of AI voice assistants")
4. Select an article style:
   - **Blog Post** - Conversational and engaging
   - **News Article** - Factual and objective reporting
   - **Opinion/Editorial** - Analysis with perspective
   - **Technical Deep-Dive** - Detailed for practitioners
5. Click **Generate Article**

Articles can be refined with AI-assisted feedback and are saved on the **Articles** page.

### Command Center

The Command Center (`/compose`) is your hub for social media content creation:

**Writing Posts Yourself:**
The **Write Manually** tab is the first one in the **Create Posts** card, and no AI model is involved. Write the post, tick the platforms (and, where a platform has several connected accounts, which of them) it should go to, optionally add an image or a video (an uploaded MP4/MOV up to 100 MB, or a public URL; a post with a video publishes the video instead of any image, and Instagram sends it as a Reel), and press **Save Post**. If a platform will have trouble with the video (too short, too long, too large), you are told right after saving. It is saved as one card with a row per ticked account, exactly like a generated post, so you can then edit, queue, schedule or post it the same way. A counter shows the post's length against each ticked platform's limit and asks before saving something too long for one of them. The tab you used last is reopened next time, so choosing to generate isn't undone by Write Manually being first. (There is also a quick "Write a New Post" form under the saved posts list.)

**Generating Posts:**
1. **From Prompt** - Enter any topic or idea and let AI generate platform-optimized posts
2. **From URL** - Paste a URL (including GitHub repos) and the system extracts content to generate relevant posts
3. **From Text** - Paste existing content and transform it into social media posts
4. **From Images** - Drop in images and use a vision model to generate posts grounded in what they show
5. **From Saved Source** - Search your saved pages by title, address or description and write from one again. An address that is not saved yet can be opened as a new page from the same box

The four ways used most are in view; **More ways** shows From URL, Text, Images and File. For each generation, select target platforms and how many posts to write for each; the button says the total. **Image** and **Options** (who is speaking, tone, extra instructions, AI provider and model) are folded away, and each says on its own line how it is set.

**Managing Posts:**
- Copy, edit, mark as used, post immediately, add to queue, schedule for a specific time, or delete
- Attach images from uploads or stock photo search
- Bulk edit, delete, or find-and-replace across posts

**URL & GitHub Sources:**
When generating from URLs or GitHub repos, extracted content (article body, repo metadata, README) is saved automatically. Access the **Sources** page to reuse content for future generations.

### Content Library

The **Library** page catalogues a media archive on disk and sorts it by year and category. It is designed for archives that are far larger than your free disk space: a cloud folder whose files are mostly placeholders, so it separates work that is free from work that costs a download, and never spends the latter without telling you first.

**Setup:**
1. Add the archive you want sorted as a folder
2. If you have a folder you already sorted by hand, add it too and press **Learn categories**: its subfolder names become your starting taxonomy. This is optional; with discovery enabled the Library can build a taxonomy from nothing
3. Press **Scan**. This reads only file metadata, so it downloads nothing and finishes in seconds even for tens of thousands of files

The scan alone gives you a browsable catalogue: files by year, file kinds, total size, how much is stored locally versus in the cloud, and duplicate groups with the space they waste.

**Classifying:**

Press **Estimate cost** before running anything. It measures your archive's real download throughput and reports exactly how much will be downloaded, roughly how long it will take, and what percentage of the archive the run will cover, and then refuses to start a run that would not fit on your disk.

Classification runs cheapest-first:

| Tier | Signal | Downloads? | Cost |
|------|--------|-----------|------|
| Path and filename rules | folder and file names | no | free |
| Vision captions | a sampled frame per event | yes | free (local model) |
| Speech transcripts | audio from video | yes | free (local model) |

Options worth knowing:

- **Years**: scope a run to a year range and work through a large archive in stages
- **Discover new categories** (on by default): lets the classifier name subjects your folders never covered. A name is adopted once it recurs across 3 events; rarer proposals are saved switched off in the Categories panel for you to promote with one click
- **Cloud mapping**: sends only the short text step to a cloud model, which is meaningfully more accurate at matching a caption to a category. Images are never sent
- **Max file size**: the per-file download ceiling. Events whose smallest file exceeds it are deferred rather than downloaded, and a later run with a higher ceiling will pick them up
- **Resume** (on by default): skips events an earlier pass already finished, so an interrupted run continues instead of starting over

**Reviewing and copying:**

Build a copy plan, choose `Category/Year` or `Year/Category`, set a minimum confidence, and approve per category. Nothing is copied until you approve it, files are **copied rather than moved**, and an undo manifest is written into the destination so the whole operation can be reversed. Anything the classifier could not place lands in `Unsorted` for review rather than being guessed at.

### Schedule Management

The **Schedule** page provides full queue management for automated publishing:

**Time Slots:**
- Configure recurring posting times (daily or specific days of the week)
- Assign slots to specific platforms
- Set daily posting limits per platform
- Enable/disable slots as needed

**Queue Features:**
- **Drag-and-drop reordering** - Rearrange posts by dragging the grip handle
- **Filter by status** - View pending, posted, failed, or cancelled posts
- **Filter by platform** - Show only one platform's posts
- **Post Now** - Immediately publish any pending post (remaining posts auto-redistribute)
- **Edit time** - Change the scheduled time for any pending post
- **Bulk actions** - Select and delete multiple posts at once

The background worker checks every 60 seconds and publishes posts when their scheduled time arrives.

### Creating JIRA Tickets

Create JIRA issues directly from extracted action items. Set the following environment variables:

- `JIRA_BASE_URL` - e.g., `https://example.atlassian.net`
- `JIRA_EMAIL` - email associated with an API token
- `JIRA_API_TOKEN` - your JIRA API token
- `JIRA_PROJECT_KEY` - project key for new issues

Select action items on any results page and click **Create JIRA Tickets**. Each ticket includes the source context (episode title and summary) so your team has immediate background. Ticket status syncs live from JIRA whenever you view the tickets page.

### Brands

A brand is a business you post as: what it does, who it talks to, what its posts
are for, its offers and links, how it sounds, what it never says, its colors and
its logo. Open **Create > Brand** to set one up in three steps:

1. **Your website.** Insights reads the home page and up to five more pages on
   the same site. No website, or one built entirely in JavaScript (which gives
   almost no words to read)? Describe the business in a few sentences instead.
   If Outreach is set up, what you wrote there is used word for word.
2. **Three questions.** Who you are talking to, why you post, and which
   connected accounts speak for this brand. How you sound is learned from what
   those accounts already published.
3. **Review.** Every answer can be edited and says where it came from. Nothing
   uses the brand until you press **Save brand**, and you can leave at any step
   and pick it up again.

From then on every draft is told who is speaking: Compose, articles, their social
posts and AI edits, the Content Agent, and drafts Claude or Codex write over MCP.

- **More than one brand.** Each connected account speaks for one brand, and the
  accounts you tick decide which one writes. If they belong to two, Insights asks
  before writing anything: choose one under **Write as**, or untick an account.
  A content brief is asked when it is saved, because it runs on its own.
- **Articles** have no account, so they use the brand marked *Writes your
  articles*, or the one you pick under **Write as**. An article's posts and edits
  keep the brand it was written as, and its posts are refused for a platform whose
  default account speaks for another brand.
- **No brand** under **Write as** writes exactly what Insights wrote before brands.
- An account that speaks for no brand has no say: ticked alone, its drafts are
  written without one.
- **Read the website again**, on a saved brand, fills in fresh text for you to
  check. It saves nothing by itself.

Website text is treated as material to read, never as instructions, and the reader
refuses private addresses, including through a redirect. Drafting a profile makes
one AI call, metered as `brand_profile` under Usage & cost.

Verify with `python scripts/check_brand.py <section>` (see the file for the
sections).

### Plan

**Plan** turns a strategy into a month of posts. Nothing goes out until you
approve it.

1. **Strategy**, one per [brand](#brands): three to five themes with a share of
   the posts each, words your readers search for, and how many posts a week on
   each platform, as words only, with a picture or as a carousel. Pictures are
   [graphics](#graphics-and-carousels) in your colors, or a stock photo when they
   cannot be drawn. **Suggest themes for me** drafts
   it from your brand, your recent posts and the ones that did best. Shares that
   do not add up to 100 are scaled when you save.
2. **Plan the month.** Insights picks free posting times, best hours first when
   [Results](#results) has found any, spreads the posts over the days and shares
   them out by theme. It works around what is already queued (your own queued
   posts count towards the numbers), never passes a daily limit, and leaves out
   topics covered in the last 90 days. Posts that do not fit are reported.
   Planning a month again only fills its gaps.
3. **Approve.** Drafts are written a week before their time, or all at once with
   **Write them all now** when you want to approve the month in one sitting. Each one is shown as
   it will look on every platform it goes to, with **Approve**, **Edit** and
   **Skip**. By keyboard: `A`, `E`, `S`, and `U` for Undo. On a phone, swipe right
   to approve and left to skip. A draft that is too long, or an Instagram post
   without a picture, says what to fix before it can be approved. **Change the
   picture** opens it in the editor, and **Use a photo instead** swaps it.

An approved post keeps its time. When another post is missed or fails, or you
change posting times or limits, the rest of the queue moves around it. If the
planned post itself fails, it moves alone to the next free time.

Until it is approved, a draft exists only here: it is not on Compose and nothing
can queue it. **Clear what is not approved** empties a month and leaves approved
posts alone. Writing stops for the day at the amount set under **More choices**
in the strategy, which counts everything the AI writes in the background.

Verify with `python scripts/check_month_plan.py <section>` (see the file for the
sections).

### Graphics and Carousels

**Make a graphic** and **Make a carousel**, on every card in Compose without a
video, turn the post's own words into finished pictures. The Plan does the same
for its drafts.

- **Eight designs:** quote, tips list, big number, question, myth and fact,
  checklist, announcement, before and after. Insights fills in the ones that suit
  the post and you pick. A carousel is a cover, one idea a slide, and a closing
  slide, 3 to 10 in all. **Picture designs** on the Brand page is where you tick the
  designs you like.
- **What you see is what gets posted.** Click any words to change them. The
  preview is the page the picture is drawn from. Text is sized to fit and never
  cut: if it is too long, Insights says by how much.
- **The words come from the post.** A number the post does not state, or a quote
  that is not in it, is refused. What you type yourself is up to you.
- **Your colors, always readable.** Four looks are made from the brand's colors,
  and every text has at least 4.5 to 1 contrast on what is behind it. The brand's
  name, website and logo sign each picture.
- **Shapes:** portrait, square, wide, and Story, which goes out as an Instagram
  Story. A photo from the post or from your Content Library can sit behind the
  words. A library file that is still in the cloud is downloaded only when you
  pick it.
- **Several pictures on every platform.** A carousel goes out as one post with all
  its slides on Instagram, Threads, X, Facebook and LinkedIn. (Instagram, Threads,
  X and LinkedIn take up to 20 images.) If a platform does not take one of
  them, nothing is posted there. Each slide's words are sent as its description
  for people who cannot see it, on Instagram, Facebook and LinkedIn.
- Setting another image on a card replaces its carousel on every platform.

Drawing needs Playwright and its browser, once:
`python -m playwright install --only-shell chromium`. It runs on your computer,
with no network access. Meta's platforms fetch pictures from a public address, so
Instagram, Threads and Facebook need Cloudinary set up, as for any image.

Verify with `python scripts/check_graphics.py <section>` (see the file for the
sections).

### Clips and Captions

**Create > Videos** does three things with a video of yours, from a file or from
the Content Library. Use videos you have the rights to.

- **Clips from a long video** (up to 4 hours). Insights listens to every word and
  picks the moments that work on their own, 15 to 60 seconds each, up to eight, and
  says why. Tick the ones you want, find more, or start one at any sentence.
- **Captions on a video**, and a **new shape** for one (up to 15 minutes each):
  vertical, portrait, square, wide, or as it is. The whole picture over blurred edges,
  or filling the frame with a crop you move.

Then:

- **Captions light up word by word** in your brand's color, in three styles. In tests
  with real speech, 98 to 99 words in 100 light up within 0.15 seconds of being said.
  Click a word to fix it, everywhere it was misheard if you like, or to start or end the
  clip there. Dotted words are the ones worth checking. Cuts fall between words, in
  the silence when there is one.
- **What you see is what you get.** The preview and the finished file draw their
  captions with the same script. Once a clip is made, the page plays the file itself.
- **Phone footage comes out right.** HDR is brought back to natural color, sideways
  video is turned upright, and uneven frame rates are evened out.
- **Finished clips become drafts in Compose**, with a post written from what is said in
  the clip and nothing else, on the accounts of the brand you picked. Nothing is queued or
  posted. You can also download the file.
- **The work runs in the background,** one video at a time, and picks up where it was
  after a restart.

Everything happens on your computer, with FFmpeg. The sound stays on this computer; only the
transcript goes to the AI you have set up, to pick the moments. Files are kept in
`~/.insights/videos` until you delete the video on the Videos page. A library original is
only read. If it is still in the cloud, its size is shown first, and Insights never
takes the last 5 GB of your disk.

**Words are heard better by a larger model.** With `whisper-cli` (whisper.cpp) and a model
such as `ggml-large-v3-turbo.bin` in `~/.cache/whisper`, Insights takes the words from it
and the times from mlx-whisper. Without them it uses mlx-whisper's small model, or
faster-whisper on other systems.

| Setting | Default | What it does |
|---------|---------|--------------|
| `VIDEO_FOLDER` | `~/.insights/videos` | Where videos and clips are kept |
| `VIDEO_SPEECH_MODEL` | the best one found | A whisper.cpp `.bin` file, or the name of an mlx-whisper or faster-whisper model |

Files are MP4 (H.264, 30 frames a second, or 24 or 25 when that is how it was filmed) inside
every platform's documented limits. X documents nothing larger than 1280 by 1024, so X is
sent a smaller copy. Platforms fetch videos from a public address, so posting them needs
Cloudinary, which takes up to 100 MB.

Verify with `python scripts/check_studio.py <section>` (see the file for the sections).

### TikTok, from Your Phone

TikTok does not give its posting API to a tool that posts to your own account, so
Insights gets everything ready and you post it in the TikTok app.

1. On a Compose card with a video, or on a finished clip in **Videos**, press **Send to my
   phone for TikTok**
2. Open **TikTok** in Insights and point your phone's camera at the code. Do it once: add
   the page to your home screen, and it always shows what is waiting
3. On the phone: copy the text, share the video to TikTok, paste, post. Then press **I
   posted it**. It can be undone

The page needs no sign-in. Its link holds a long random key that opens only what is
waiting for TikTok. **Make a new link** ends the old one. A posted video's file is
deleted after a week.

**A phone hands a video straight to another app only on an https address.** Insights
looks for one that answers: `PHONE_URL`, then the public address you already use for
sign-ins or webhooks, such as an ngrok or Cloudflare tunnel. Without one the page works while your phone is on the
same Wi-Fi as this computer, and there you save the video first and pick it in TikTok. That
needs `INSIGHTS_NETWORK=true` in `.env`, because Insights otherwise answers this computer only.

| Setting | Default | What it does |
|---------|---------|--------------|
| `PHONE_URL` | found by itself | The https address your phone should use, such as `https://insights.example.com` |
| `PHONE_FOLDER` | `~/.insights/phone` | Where the waiting videos are kept |

Verify with `python scripts/check_tiktok.py <section>` (see the file for the sections).

### Results

**Results** shows what worked: your best posts against what the account usually
got around the same time, what those posts share, and the hours that do better
or worse. **Write more like this** opens Compose with that post as the example.

Insights reads each post after 1 hour, then 1, 3, 7 and 30 days. Posts from before
this existed are read once. Reading never changes anything on a platform.

| Platform | What it needs |
|----------|---------------|
| Threads | `threads_manage_insights`: add it to your Meta app, then press **Reconnect Threads** on the Results page |
| Instagram | `instagram_business_manage_insights`, the same way. A story can only be read for 24 hours |
| Facebook | `read_insights` for views, the same way. Likes, comments and shares are read without it. Facebook gives views only for Pages with 100 likes or more |
| X | Nothing new, but X charges for every post read, so it is off until you set a daily limit. Insights counts half a cent a post, the dearer of X's two rates, and stops at the limit |
| YouTube | Nothing new. Views, likes and comments, 50 videos to a question. YouTube lets an app keep numbers for 30 days, so older ones are read again or deleted |
| LinkedIn | Not available: LinkedIn gives a member's numbers only to apps it approves for its Community Management API |

Reconnect asks again for the permissions that already work (links as replies,
Outreach, direct messages), so nothing else stops.

An hour or a kind of post is called better or worse only when it differs by at
least 15% and luck is an unlikely reason, allowing for how many were compared.
Below 40 measured posts there is no answer. A suggested time change moves only
that platform's queued posts, keeps their order, and can be undone for a few
seconds. A number a platform does not give is left out, never shown as 0.

| Variable | Default | Description |
|----------|---------|-------------|
| `RESULTS_ENABLED` | `true` | Read results in the background. The button on the page works either way |
| `RESULTS_MINUTES` | `15` | Minutes between rounds, at least 5 |

Verify with `python scripts/check_results.py <section>` (see the file for the
sections).

### Managing Accounts and Cross-Posting

Open **Accounts** in the navigation to see every connected login, grouped by
platform.

#### Connecting more than one account on a platform

1. Click **Connect** for a platform to add your first login, then **Connect
   another** to add a second (or fifth) on the same platform
2. Each login keeps its own credentials. Re-authorising an account you already
   connected refreshes it in place rather than adding a duplicate
3. Click **Rename** to name an account ("Work", "Studio"). The name is what
   tells two accounts on the same platform apart everywhere they appear
4. Click **Make default** to choose which account a bare platform name means.
   Anything that does not name an account, including posts saved before you
   connected a second one, goes to the default
5. Click **Disconnect** to remove one login. The platform's other accounts keep
   working; any queued posts aimed at the removed account are taken out of the
   queue rather than quietly published from a different account

#### Sending one post to several platforms and accounts

In the Command Center, each saved post is a card with a chip per destination:
one chip per platform, and one chip per account where a platform has more than
one connected.

- **Tick a chip** to send this card's copy there. Ticking creates that
  destination's post; unticking removes it
- **🚀 Post to all** publishes the same copy to every ticked destination in one
  action. Targets are published independently, so one failing does not stop the
  rest, and the result names exactly which landed and which did not
- **📅 Queue all** puts the same copy in the queue for every ticked destination.
  Each takes its own next free slot on its own platform, so two accounts on one
  platform do not land at the same minute
- When generating posts, the **Accounts** row under the platform picker chooses
  which accounts each platform writes to. Copy is generated once per platform
  whatever you pick, so aiming at two accounts costs nothing extra

### Posting to LinkedIn

#### Setup

1. Create a LinkedIn App at the [LinkedIn Developer Portal](https://www.linkedin.com/developers/apps)
2. Add the **Share on LinkedIn** and **Sign In with LinkedIn using OpenID Connect** products
3. Add `http://localhost:5001/linkedin/callback` as an OAuth redirect URL
4. Set `LINKEDIN_CLIENT_ID`, `LINKEDIN_CLIENT_SECRET`, and `LINKEDIN_REDIRECT_URI` in your `.env`
5. Click **Connect LinkedIn** in the web UI

Posts containing URLs automatically include rich link previews with title, description, and thumbnail.

#### Putting the link in the first comment

LinkedIn holds back the reach of posts that link out. To keep the link without that cost, a LinkedIn post can send its link as its **first comment**: the post goes out as plain text, an image or a video with no link in it, then the link is posted under it as a comment, as the same member.

- **Per card:** the **🔗 LinkedIn link** control on a Compose card with a LinkedIn target. *Account setting* follows the account (and says what that is), *In the first comment* and *In the post* are this post's own choice and win either way. It applies to every LinkedIn account on the card, and a LinkedIn account ticked onto the card later publishes the same way.
- **Per account:** the **Post links as the first comment** switch on a LinkedIn account on the **Accounts** page. It applies to every post of that account that has not chosen for itself.
- **What changes in the copy:** every link is taken out and posted in the comment, in order, each once. Only the lines that held a link are touched (a line that was only a link goes; a link mid-sentence closes up), so write the copy to read without it, for example "Link in the first comment". A post with no link just posts. A post that is only a link has nothing left to post and is refused before anything is sent, as is a comment longer than 1,250 characters.
- **No preview card:** a post that keeps its link in the body gets LinkedIn's link-preview card; one that moves it to the comment does not. With an image attached it goes out as an image post.
- **Permission:** LinkedIn's Comments API lists `w_member_social_feed` for commenting as a member, which is more than the `w_member_social` posting needs and is granted with LinkedIn's *Community Management API* product. Add it to `LINKEDIN_SCOPES`, and reconnect LinkedIn on the Accounts page. Until then LinkedIn answers 403, which the card shows with LinkedIn's own words. The request follows LinkedIn's published Comments API; it has not been run against a live account from this codebase.
- **When the comment fails:** the post stays live and is reported as posted exactly once (a failed comment never makes the scheduler post it again). The card shows why, the link to paste by hand, and **Retry comment**, which sends only the comment, with the words and post id kept at the time, as the account the post was published as. A rate limit (429) and a post LinkedIn has not finished creating (404) are tried once more automatically; nothing else is repeated, because a dropped connection may have created the comment.
- **When LinkedIn refuses for want of permission (403):** the account's later links stay in the post (see *When the platform refuses the permission* below), so a scheduled post never goes out with its link nowhere.
- **Routes:** `POST /compose/post/<id>/link-comment` with `mode` = `on`, `off` or `default` (and `post_ids` for the card, and `platform` = `linkedin`, `threads` or `twitter`, LinkedIn when left out) sets the card's choice for that platform; `POST /compose/post/<id>/link-comment/retry` (with the same `platform`) retries a failed comment; `POST /accounts/<id>/link-in-comment` with `enabled` = `true` or `false` sets a LinkedIn, Threads or X account's default. The Post now and whole-card publish replies carry a `first_comment` outcome (`status` `posted`, `failed` with the reason, or `kept`).

#### Threads and X: the link in the first reply

Threads and X also show posts that link out to fewer people, so a post there can send its link as its **first reply** instead: the post goes out without the link, then the link is posted as a reply to it, from the same account. It works like the LinkedIn first comment above, with the same rules for the copy, the same "a failed reply never fails or repeats the post", and **Retry reply** on the card.

- **Per card:** each platform on a Compose card has its own control (**🔗 Threads link**, **🔗 X/Twitter link**, **🔗 LinkedIn link**), so a card can put the link in the first reply on X and keep it in the post on Threads.
- **Per account:** the **Post links as the first reply** switch on a Threads or X account on the **Accounts** page.
- **Threads permission:** replying needs `threads_manage_replies`, which plain **Connect** does not ask for. Add it to the Meta app's Threads permissions, then press **Reconnect with reply permission** under the Threads account on the Accounts page (it asks for the configured `THREADS_SCOPES` plus `threads_manage_replies` and nothing else). The Outreach *Reconnect with engagement permissions* button also includes it.
- **X:** the reply is a post with `reply.in_reply_to_tweet_id` set to the post just made, which needs no permission beyond `tweet.write`. X limits API replies on self-serve tiers to posts that mention or quote you, but a reply to your own post (a thread) is not limited.
- **Length:** a reply is never trimmed (a cut link is broken), so a reply longer than the platform takes (500 characters on Threads, 280 on X, counted as written even though X counts each link as 23) is refused before anything is sent.
- **No preview card:** the post goes out with no link preview; the reply carries it.
- Neither has been run against a live account from this codebase: the requests follow Meta's and X's published reply APIs.

#### When the platform refuses the permission

If LinkedIn, Threads or X refuses a link comment or reply because the connection may not make it (a 403, or Threads' permission errors), the post is still live and the card offers Retry as usual. On top of that the account is marked, and while it is marked its **links stay in the post**: the next posts go out with their link in them and no reply is attempted, and the card notes that the link was kept. The Accounts page shows the reason under the account. The mark is lifted when the account is reconnected, when a retried comment or reply posts, or when its switch on the Accounts page is saved again. A rate limit or an outage does not mark the account.

### Posting to Threads

#### Setup

1. Create a Meta App at the [Meta Developer Portal](https://developers.facebook.com/apps/)
2. Add the **Threads API** use case and request `threads_basic` and `threads_content_publish` permissions
3. Add your HTTPS redirect URI in Threads API settings
4. Set `THREADS_APP_ID`, `THREADS_APP_SECRET`, and `THREADS_REDIRECT_URI` in your `.env`
5. Click **Connect Threads** in the web UI

> **Local Development:** Meta requires HTTPS for OAuth redirects. Use [ngrok](https://ngrok.com/) to create a tunnel:
> ```bash
> ngrok http 5001
> ```
> Then set `THREADS_REDIRECT_URI` to the ngrok HTTPS URL and add it to your Meta app settings.

### Posting to Facebook

#### Setup

1. Create a Meta App at the [Meta Developer Portal](https://developers.facebook.com/apps/) (or reuse your Threads app)
2. Add the **Facebook Login** product and request `pages_manage_posts` and `pages_read_engagement` permissions
3. Add `http://localhost:5001/facebook/callback` as an OAuth redirect URI
4. Set `FACEBOOK_APP_ID`, `FACEBOOK_APP_SECRET`, and `FACEBOOK_REDIRECT_URI` in your `.env`
5. Click **Connect Facebook** in the web UI and authorize the Page you want to post to

Posts are published to the selected Facebook Page with text and an optional image or video attachment.

### Posting to X/Twitter

#### Setup

1. Create a project and app at the [X Developer Portal](https://developer.x.com/)
2. Enable **OAuth 2.0** with the **PKCE** type and set the callback URL to `http://localhost:5001/twitter/callback`
3. Request at minimum the `tweet.read`, `tweet.write`, `users.read`, `media.write`, and `offline.access` scopes (`media.write` is what image and video uploads need)
4. Set `TWITTER_CLIENT_ID`, `TWITTER_CLIENT_SECRET`, and `TWITTER_REDIRECT_URI` in your `.env`
5. Click **Connect X** in the web UI

X/Twitter uses the v2 API with pay-per-use pricing. Text posts cost $0.01 each. Image uploads use the chunked media upload endpoint (max 5 MB per image).

> The default scopes now include `media.write`, which X's v2 media upload endpoint requires for images and videos alike. A login connected before this was added has to be **connected again** once (Accounts → Connect on X; signing in as the same login updates its token in place); until then a video post fails with a message saying so.

### YouTube

#### Setup

YouTube wants every app to have a Google project. Yours is free and takes about ten
minutes, once. **Accounts > YouTube > Set it up** (`/youtube/setup`) shows each step with links:
make the project, switch on the YouTube Data API, press **Publish app** so it says **In
production** (left on Testing, Google signs you out every seven days), create a web client, and
put `YOUTUBE_CLIENT_ID` and `YOUTUBE_CLIENT_SECRET` in your `.env`. Google then warns that it
has not verified the app, which is expected, because it is your own.

#### Posting

- A YouTube post needs a video. Upright or square and up to 3 minutes, YouTube makes it a
  **Short**. There is nothing to choose: it decides from the file
- The card has the title (up to 100 characters), who can see it, and whether it is made for
  kids. The post's text is the description, up to 5,000 bytes. Text that is too long is never
  cut: the card says so and the post waits
- An upload that is interrupted carries on where it stopped, also after a restart, and a video
  is never uploaded twice
- YouTube takes a video first and judges it after. Insights waits for the verdict. A rejected
  video is a failed post with YouTube's reason, and one that YouTube keeps private although
  you asked for public is shown as private on the card and in the queue, not as a success
- YouTube allows 100 uploads a day from a project. A Shorts limit of your own goes in
  **Daily limits** on the Schedule page
- **Disconnect** also takes the permission back at Google, and deletes that channel's numbers

Insights uses YouTube's API services, so [YouTube's Terms](https://www.youtube.com/t/terms) and
[Google's Privacy Policy](https://policies.google.com/privacy) apply. Numbers are read again or
deleted after 30 days.

Verify with `python scripts/check_youtube.py <section>` (see the file for the sections).

### Posting videos

Every Compose card has a **🎬 Add Video** control under the image, and the **Write a New Post** box has the same control (a file or a URL) that attaches the video to every account you tick. Upload an MP4/MOV (up to 100 MB, needs Cloudinary), paste a public video URL, or pick one you uploaded before. The video is stored on every row of the card, so it follows the card when you tick another platform or use **Add Platform** in bulk.

| Platform | How the video is sent | Documented limits |
|----------|----------------------|-------------------|
| LinkedIn | Videos API: 4 MB parts uploaded with ETags, finalized, then the post is created once the video is `AVAILABLE` | 3 s – 30 min, ≤ 500 MB, MP4 |
| X | Chunked media upload (`tweet_video`, segments ≤ 5 MB) and a wait for processing. A video larger than 1280 by 1024 is sent as a smaller copy | ≤ 20 min without Premium, ≤ 1 GB here |
| Threads | `VIDEO` container, polled until `FINISHED`, then published | ≤ 5 min, ≤ 1 GB, MP4/MOV |
| Facebook | Page `/videos` edge by `file_url`, caption as the description | ≤ 20 min, ≤ 1 GB |
| Instagram | Published as a **Reel** (a format you chose on purpose, such as carousel or story, is kept) | 3 s – 15 min |
| YouTube | Resumable upload in 4 MB pieces, then a wait for YouTube's verdict | ≤ 15 min until the channel is verified, ≤ 1 GB here |

- **The video replaces the image.** A card with a video posts the video; its image is not sent.
- **No silent downgrade.** If a video can't be uploaded, processed or fetched, that target fails with the platform's reason. Image posts still fall back to text; video posts never do, because the copy was written to go with the video.
- **Warnings when you attach.** Size and, for uploads, length are checked against each platform's limits and shown under the card (red = will be refused, amber = may be). Platform limits change, so the platform has the last word.
- **LinkedIn, X and YouTube download the video first** (they need the bytes), through the same SSRF-hardened fetch as the rest of the app and streamed to a temp file capped at 1 GB. Threads, Facebook and Instagram fetch the URL themselves, so it must be publicly reachable.
- **Instagram Reel cover and collaborators.** Instagram cannot change a Reel's cover frame or add collaborators once it is published, so set them on the post first: `POST /compose/post/<id>/reel-options` with `thumb_offset_ms` (where the cover is taken, in milliseconds; Instagram uses the first frame otherwise, which is often blank on a video that fades in) and `collaborators` (up to three usernames, a list or a comma-separated string). The collaborators are the same list as the **Collaborators** field on every Instagram card (written to each Instagram account on the card), so the two always agree; the cover frame belongs to the post it is set on. They are sent whenever the post publishes, from Post now or the queue; an empty body clears both, and a key left out stays as it is. Collaborators see an invite, and the Reel shows on their profiles once they accept.
- **Long videos take a while.** A video post can wait several minutes for the platform to process it, so "Post now" on a long clip is slow; queueing it avoids waiting in the browser.
- Verify with `python scripts/check_video.py <section>` (see the file for the sections) and `python scripts/run_video_regressions.py`. They use fake platform clients, so they never post anywhere.

### Posting to Instagram

#### Setup

1. Create a Meta App at the [Meta Developer Portal](https://developers.facebook.com/apps/) and add the **Instagram** product ("API setup with Instagram login")
2. Under that product, copy the **Instagram App ID** and **Instagram App Secret** (these differ from the Meta app's own ID/secret)
3. In **Set up business login**, add an **HTTPS** redirect URI (e.g. `https://localhost:5001/instagram/callback` or your public tunnel URL)
4. Under **App roles → Roles**, add your Instagram account as an **Instagram Tester**, then accept the invite in the Instagram app (*Settings → Apps and websites → Tester Invites*)
5. Set `INSTAGRAM_APP_ID`, `INSTAGRAM_APP_SECRET`, and `INSTAGRAM_REDIRECT_URI` in your `.env`
6. Click **Connect Instagram** in the web UI and authorize

Requires a professional (**Business** or **Creator**) Instagram account. In Meta dev mode, tester access is sufficient for single-user posting: no App Review needed.

#### Post formats

In the Command Center, each Instagram post has a **format selector**:

- **Feed**: a single image (auto-attaches a stock image if none is set)
- **Carousel**: 2–10 images and/or videos
- **Reel**: a single video
- **Story**: a single image or video (no caption; Stories expire after 24h)

Media is publicly hosted via Cloudinary (image/video upload) or a pasted public URL. Instagram has no text-only feed posts, so every post needs media. Videos must be MP4/MOV (H.264/AAC, ~90s), Instagram rejects unsupported codecs/aspect ratios/durations, which the app surfaces as a readable error.

### Outreach

The **Outreach** page (`/outreach`) works on leads for your program: people who
opted in to a lead magnet, the texts that start and keep a conversation going,
and the calls you make yourself. An agent reads replies and drafts the next text
around the clock. **Nothing is sent until you press Send** on a draft; the agent
has no way to send.

- **Queue**: every draft waiting on you, with the lead, why the agent wrote it,
  the conversation so far and a segment counter. Edit it and **Send**, or
  **Regenerate** it with an instruction ("shorter", "mention the quiz"), or
  **Skip** it. A text from a number Insights does not know waits here until you
  create a lead for it or link it to one.
- **Leads**: the pipeline (new, contacted, replied, booked, enrolled, not a fit)
  with each lead's history, consent and opt-out, and **Merge** for duplicates.
  **Import leads** takes a CSV or Excel export (Kartra's columns are recognised),
  shows what it would do first, and asks which form the people signed up through
  and the exact consent wording it showed. That attestation is stored on every
  lead, per channel: only tick "texts" if the wording covered texts.
- **Calls**: leads who agreed to calls, best first. **Prepare brief** writes a
  one-screen brief (who they are, what they took, an opener, questions, likely
  objections, the next step); the button dials them; **Log call** records how it
  went, moves the stage and drafts the follow-up text.
- **Setup**: **Your business context** (your business name, the field you work
  in, what you offer, who it is for, how you sound, and the name a first text
  comes from), the **offers** (the only links a text or reply may carry, such as a
  free guide, a quiz and your booking link, each with **Match words** an import
  uses to recognise who took it), and the limits.

Nothing about any business ships with the app: a new install starts with an
empty business context, and the agent drafts nothing (and the Queue says so)
until the business name, field, offer and audience are filled in. Every text,
reply, call brief and conversation-starter post is written from that context,
and the first text to anyone is refused until it has a sender name.

Send checks these on the server every time, whatever the page shows:

- the person agreed to texts, or texted you in the last 24 hours;
- they have not opted out (STOP, UNSUBSCRIBE, CANCEL, END, QUIT, STOPALL, REVOKE
  or OPTOUT; START undoes it) and are not marked do-not-contact;
- it is between 8am and 8pm (configurable) in their time zone, taken from their
  number or set on the lead;
- they have had fewer than 3 texts or calls in 24 hours (Florida's FTSA limit),
  counting texts other tools sent from your number;
- today's send cap is not reached and texting is not paused;
- they have not replied since the draft was written;
- every link is one of your offers.

The first text to a person ends with your signature and "Reply STOP to opt out".
A draft is sent once, however many times Send is pressed. If Twilio does not
confirm a send, the text is marked *outcome unknown* and is never sent again
automatically; the agent looks it up at Twilio and marks it sent, or failed and
safe to retry. Carrier errors 30034 (number not registered for A2P 10DLC) and
30007 (filtered as spam) pause texting until you resume it in Setup.

Setup:

1. Add the `TWILIO_*` values to `.env` and restart. Replies are read from
   Twilio's API on every pass, so your number's own webhook settings are left
   alone and the app needs no public URL.
2. Make sure the number is registered for this kind of message (an A2P 10DLC
   campaign or toll-free verification); carriers block unregistered texts.
3. Fill in Setup, then import your opt-ins.
4. Set `OUTREACH_ENABLED=1` and restart to have the agent run every
   `OUTREACH_TICK_SECONDS`. Without it, **Run now** runs one pass.

#### Conversations on your posts

Every `OUTREACH_SOCIAL_MINUTES` the agent reads the replies, comments and
mentions on your posts from the last two weeks (Threads, Instagram, your Facebook
Page, and X mentions when `OUTREACH_X_MENTIONS=1`). For each one it decides
whether a reply is worth writing (spam, bots and hostile messages get none) and
whether the person looks like a lead, and drafts a public, in-thread reply into
the Queue. A reply card shows the platform, what the person wrote with a link
to it, and **Reply on Threads** (or Instagram, Facebook, X). The person becomes a
lead, recognised again by their handle.

Replying in public needs no texting consent or texting hours, but Send still
refuses after an opt-out or do-not-contact, a reply with no comment to answer,
a newer message in the same conversation, more than 3 replies to one person a
day, a reply over the platform's length, or a link that is not one of your
offers. If you answer a comment yourself on the platform, its draft closes on the
next pass. A reply whose answer was lost is marked unknown and settled when it
shows up on the post.

Reading and replying need permissions your accounts were not connected with.
Add them to the Meta app first (`threads_read_replies`, `threads_manage_replies`,
`threads_manage_mentions`, `threads_keyword_search`,
`instagram_business_manage_comments`, `pages_manage_engagement`,
`pages_read_user_content`), then press **Reconnect with engagement permissions**
for each account in Setup. Plain **Connect** still asks only for the configured
scopes, so a permission Meta has not enabled cannot break it. Setup shows each
source's state; one that says *Needs permission* rests for a few hours instead of
asking on every pass. X only lets apps reply to people who mentioned you; when
X refuses, the card offers **Open on X** with your words filled in, and **I posted
it** once you have.

#### Threads keyword search

Every `OUTREACH_SEARCH_MINUTES` the agent runs the keyword search lines in Setup
(for example "how do I get started in ...") for recent Threads posts, within the
searches-per-day budget, and drafts a helpful reply only to people who sound
like your ideal lead. Meta returns other people's posts only after App
Review approves `threads_keyword_search` for the app; until then the search sees
only your own posts.

#### Live webhooks

- **Kartra opt-ins:** set `KARTRA_WEBHOOK_SECRET` and `OUTREACH_PUBLIC_URL`, then
  in Kartra send "lead subscribes to list" to
  `<OUTREACH_PUBLIC_URL>/kartra/webhook?secret=<KARTRA_WEBHOOK_SECRET>`. A new
  opt-in becomes a lead at once, with the consent you attested for webhook
  opt-ins in Setup (and none until you do). It never clears an opt-out.
- **Twilio replies (optional):** replies already arrive by polling. To get them
  instantly, point the number's incoming-message webhook at
  `<OUTREACH_PUBLIC_URL>/twilio/sms`; only signed requests are accepted. Leave it
  if another tool (Kartra) uses that webhook.

#### Conversation starters

**Create the conversation-starter brief** in Setup makes one weekly Content
Agent brief that drafts question posts for your audience into
Compose, for you to review and schedule. Replies to them land in the Queue.

Drafts use the app's LLM (`LLM_PROVIDER`, or `OUTREACH_MODEL`), metered on
`/usage` under `outreach`, within the daily draft and spend caps in Setup. This
is a tool, not legal advice: check your consent wording and texting practices
with whoever handles your compliance.

Verify with `python scripts/check_outreach.py <section>` (see the file for the
sections). Twilio and the model are faked, so nothing is sent.

### Inbox

The **Inbox** page (`/inbox`) shows everyone who wrote to you as one
conversation per person, whatever the channel: texts, logged calls, comments
and replies on your posts, and Instagram and Facebook Page DMs. Once the person
is a lead, all their channels are one thread; before that, they are grouped by
their phone number or handle, and the conversation follows them when they
become a lead (or when two leads are merged).

- **Status.** Conversations are Open, Snoozed or Resolved. **Resolve** closes
  one (with Undo); **Snooze** hides it for an hour, until tomorrow 9:00, until
  next Monday 9:00, or until a time you pick (in the time zone from Outreach
  Setup). A new message from the person reopens a resolved or snoozed
  conversation, and a snooze ends on its own at its time.
- **Filters.** Mine, Unassigned, by channel, by label, *Needs reply* (their
  message is the latest), and search over names, numbers and message text.
- **Assign and label.** Assign a conversation to any Insights user, and give it
  up to 10 labels.
- **Private note.** The composer's *Private note* mode keeps a note in the
  thread that only your team sees. Nothing is sent.
- **Canned replies.** Save the answers you give most often under a short code
  (**Canned replies** button), then type `/` and the code in any reply to insert
  one.
- **Replying.** Pick the channel (the one they wrote on last is preselected).
  The reply goes out through the same sender as the Outreach queue, so every
  rule still holds: text consent or a text from them in the last 24 hours,
  texting hours, opt-outs, daily caps, and your offers-only links for texts and
  public replies. A refused reply stays in the box with the reason. Replying to
  someone who is not a lead yet makes them one. If the agent already drafted a
  reply on that channel, the composer starts with it. A second press of Send
  never sends the same words twice.

**Instagram and Facebook DMs.** The worker reads the DM threads of each
connected Instagram account and Facebook Page every `OUTREACH_DM_MINUTES`
(default 5) while `OUTREACH_ENABLED` is on; **Check for new messages** reads
them now. A thread is fetched again only when it changed. Each person who sends
a DM becomes a lead. Meta only lets a business answer within 24 hours of the
person's last message, so past that the DM channel is shown disabled with the
reason. A DM whose delivery was not confirmed is never resent: it is settled
when it shows up in the thread, or marked not sent an hour later.

DMs need Meta's messaging permission, which plain **Connect** does not ask for:
`instagram_business_manage_messages` for Instagram and `pages_messaging` for a
Facebook Page. Add it to the Meta app, then press
**Reconnect with DM permissions** in the Inbox's **Channels** dialog (it asks for the configured
scopes, the engagement scopes and the messaging scope). Until Meta's App Review
approves the permission, only the app's own testers' accounts can use it. The
Channels dialog shows each DM source's state (reading, needs permission, needs
reconnect).

Not built: a website chat widget, email and WhatsApp channels, and Meta's
webhooks (DMs are read by polling, so they need no public URL).

Verify with `python scripts/check_inbox.py <section>` (schema, state, reply,
dm_read, dm_send, dm_auth, canned, ui, docs, dashes). Twilio and Meta are faked,
so nothing is sent.

## Completion Gates

Every claim the app makes about itself that is worth protecting has a gate in
`scripts/`: a script that proves it against a throwaway database and prints an
OK token only if it held. One command runs all of them:

```bash
python scripts/run_all_gates.py
```

A gate passes only if it exits 0 **and** prints its token, so a check that
quietly did nothing cannot read as a pass. The gates use faked platform clients,
so a run needs no credentials, makes no network calls and cannot touch your real
`insights.db`.

The runner also checks the gates themselves: every `scripts/check_*.py` must be
registered in `run_all_gates.py` (or listed in `NOT_GATES` with a reason), so a
new gate cannot be added and then never run. To add one, write `check_<name>.py`,
have it print a unique `<NAME>_OK` on success, and register it.

The same command runs in CI on every push to `main` and every pull request
(`.github/workflows/gates.yml`), so what passes there is what passes locally.

## Credits

Developed by Sedric "ShowUpShowOut" Louissaint. 

Learn more about Show Up Show Out Security at [susos.co](https://susos.co).


## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---
