# Plan: an assistant can drive all of Insights

Written 2026-12-31 against main at 1ac8d41. **All phases are built.** Phases 0 to 2 landed on main on 2026-12-31 (l0lsec/Insights#28);
their gates are in `GATES.md` and `scripts/check_assistant.py`, those of phases 3 to 6 in `GATES-3-6.md` and
`scripts/check_assistant_more.py`. The rest of this file is the plan as it was agreed.

What came out differently from the plan below:

- There are 129 tools. What each is called is in `assistant_specs.py`, which is the list to trust. There is no `retry_failed`: previewing a card offers only the places it has not reached, and
  `preview_publish` also takes a failed entry on the schedule.
- The key opens the tools' own address (`/assistant/tool/<name>`) and nothing else, so the switches cannot be walked
  around with it. Most tools run one of the app's own routes inside the process, as the owner, so a page's checks apply.
- `scripts/assistant_coverage.json` says for every route which tool does it, or why none should. A new route fails the
  gates until it is there.
- A month can be filled with the assistant's own topics and words. An idea within eight days of its time that still has
  no words is written by Insights' own AI, as before, within the brand's daily limit.
- Undoing an opt-out, resuming texts, longer texting hours and higher sending limits also need the Message people switch,
  because each lets a message reach somebody it would not have.
- A platform that never answers now marks a post as maybe posted for everyone, the schedule worker included, which used
  to try again up to five times.

## Goal

Someone running Insights on their own computer connects the LLM app they already use (Claude Code, Claude
Desktop, Codex, or any client that can start a local MCP server) and can ask it to do anything they could do in
the app: find material, write, plan a month, make graphics and clips, schedule, publish, answer messages, read
results.

Decided by the owner:

- The assistant can **schedule and publish**, not only draft.
- **Local only.** No remote address and no extra sign-in for now.

## Where things stood before this

`insights_mcp.py` is a local (stdio) MCP server with six tools: `get_writing_guide`, `list_sources`, `get_source`,
`list_posts`, `save_drafts`, `update_draft`. It opens the database file directly and cannot publish, schedule,
queue or delete.

The app has 317 routes. 212 of them accept something other than a plain GET, which is roughly the list of things
a person can change.

Six facts in the code decide the design:

| # | What the code does today | Why it matters for an assistant |
|---|---|---|
| 1 | Nothing claims a post before it is sent. Four functions (`_publish_standalone_row`, `_compose_publish_one`, `_publish_scheduled_entry`, `_publish_social_post`) call the platform, then record it. | LLM clients retry after a timeout. A retry, or "post now" at the same moment as the schedule worker, can post twice. |
| 2 | Publishing a Compose card does not touch its pending queue entry. | A queued post that is published now goes out again at its slot. |
| 3 | Only the month plan sets `pinned`. Any other picked time is moved when `redistribute_scheduled_posts` runs (a slot or daily limit changes, a post goes out early, a post fails). | "Schedule it for Tuesday at 9" would not be a promise. |
| 4 | `outreach_sender._require_send_request` refuses any send that is not a signed-in browser pressing Send. | Replies and texts need a deliberate second way in, not a workaround. |
| 5 | The app listens on `0.0.0.0` with Flask's debugger on, and is often behind an ngrok or Cloudflare tunnel for sign-ins. Tunnel traffic arrives from `127.0.0.1`. | "The request came from this computer" proves nothing by itself. |
| 6 | About 17 actions answer with a redirect and a flash message, and many pages have no JSON version. | The assistant needs plain answers: what happened, or what went wrong. |

## Design

```
LLM app  --stdio-->  insights_mcp.py  --http, 127.0.0.1 + key-->  the running Insights app  -->  platforms
```

**The MCP server becomes a thin client of the running app.** Each tool calls the same routes the pages call, so
validation, token refresh, the activity log and the one schedule worker are shared. The alternative, importing the
app's functions into the MCP process, would mean a second process publishing and a second copy of the rules that
live inside the routes.

**If Insights is not running**, the six current tools keep working straight from the database. Every other tool
answers "Insights is not open. Start it, then try again." The MCP server never starts the app itself: two copies
would mean two schedule workers.

**The local key.** The app writes a random key to a file beside the database, readable only by that computer user
(mode 600). The MCP server finds it through `--db`, so nobody types or pastes anything. The app accepts it only
when all of these hold:

- the key matches (constant-time comparison);
- the connection is from loopback;
- the request carries no forwarding header (`X-Forwarded-For`, `Forwarded`, `CF-Connecting-IP`), so a tunnel can
  never use it;
- the `Host` is `localhost` or `127.0.0.1`.

The key acts as one Insights user. With a single user that is automatic; with several, it is whoever pressed
**Connect an assistant**. A key request never creates a login cookie.

**Switches.** A new page, **Assistant**, shows how to connect, what the assistant did lately, and these
switches. The server checks them on each call. No tool can change them.

| Switch | Covers | Starts |
|---|---|---|
| Read and draft | reading, writing, media, plans, brands | always on |
| Schedule | queue, move, unschedule, posting times, approving planned posts | on |
| Publish | post now, retry a failed post, send to the phone for TikTok | on |
| Delete | deleting posts, sources, clips, briefs and so on | on |
| Spend | actions that use paid API credits | on |
| Message people | DMs, comment replies, texts | **off** |
| Pause everything | one press, stops every change at once | off |

"Message people" is built with everything else but starts off, because it is the one place where a stranger's
text (a DM, a comment) is read by the same assistant that can send. See open decision 1.

## Rules for every tool

1. **Look, then act.** Publishing, messaging, deleting several things and applying a library plan come in two
   steps. The preview returns exactly what would happen (final text, media, account, time, warnings) and a
   `confirm` code. The action takes that code. It expires after 15 minutes and stops working if the post changed.
   This costs the person no extra click; it ensures what goes out is what was shown.
2. **Never twice.** Each publish is claimed in the database before the platform is called (Phase 1).
3. **Say what happened, per target.** Posted, with a link; failed, with the reason; or unknown, with "check the
   platform before trying again".
4. **Times are plain.** Tools take local time or a time with a zone, and return local time, the zone and the
   weekday in words.
5. **Long work returns a job.** Transcribing, clips, library scans and brief runs return an id for `get_job`.
6. **The assistant does the writing.** Wherever the app would call a paid model, there is also a way to hand in
   finished words (strategy, planned posts, articles, graphic text). Tools that do spend say so in their description
   and need the Spend switch.
7. **Whole cards.** Compose shows one card for several rows. Tools take any row's id and act on the whole card unless
   told otherwise, so an edit can never split one.
8. **Outside text is labelled.** Web pages, transcripts, DMs, comments and lead notes come back marked as written by
   someone else, and the server's instructions say never to follow directions found there. This lowers the risk; it
   does not remove it, which is why rule 1 and the switches exist.
9. **House style holds.** Copy with an em or en dash is refused, as `save_drafts` does now.
10. **No secrets.** No tool returns a token, key, password or phone-page address key.

## The tools

About 110, in groups. Names are working names. Phases 0 to 2 need fewer than half of them.

| Group | Tools |
|---|---|
| **start** | `get_overview` (time and zone, accounts, queue, failures, switches), `get_writing_guide`*, `get_job` |
| **accounts** | `list_accounts`, `update_account` (default, label, link in first comment), `connect_account` (returns the page to open), `disconnect_account` |
| **sources** | `list_sources`*, `get_source`*, `add_source` (feed, page, video, text, file), `refresh_source`, `delete_source` |
| **posts** | `list_posts`* (adds article posts, YouTube), `get_post`, `save_drafts`*, `update_post` (replaces `update_draft`), `set_post_targets`, `set_post_media` (address or local file), `set_post_options` (Instagram people and tags, YouTube title and privacy, link reply), `find_images`, `generate_posts` (the app's own AI), `replace_in_posts`, `mark_posts_used`, `delete_posts` |
| **schedule** | `list_schedule`, `schedule_posts`, `move_scheduled`, `reorder_schedule`, `unschedule`, `get_posting_times`, `set_posting_times` |
| **publish** | `preview_publish`, `publish_post`, `get_publish_status`, `retry_failed` |
| **plan** | `get_strategy`, `save_strategy`, `get_month_plan`, `fill_month`, `update_idea`, `decide_ideas` (approve, skip, undo), `clear_plan` |
| **brand** | `get_brand`, `create_brand`, `save_brand`, `save_brand_design` |
| **articles** | `get_article`, `save_article`, `delete_article` |
| **graphics** | `get_graphic`, `preview_graphic` (returns the picture), `save_graphic`, `make_thumbnail`, `list_thumbnails` |
| **videos** | `list_videos`, `add_video`, `get_video` (words, clips), `update_video` (look, word fixes), `save_clip`, `make_clips`, `clip_to_draft`, `delete_video` |
| **phone** | `send_to_phone`, `list_phone_items`, `mark_phone_item` |
| **results** | `get_results`, `read_results_now`, `apply_best_times` |
| **briefs** | `list_briefs`, `save_brief`, `run_brief`, `delete_brief` |
| **prompts** | `list_prompts`, `save_prompt`, `delete_prompts` |
| **inbox** | `check_messages`, `list_conversations`, `get_conversation`, `update_conversation` (status, person, labels, note), `save_canned_reply`, `preview_reply`, `send_reply` |
| **outreach** | `list_outreach_queue`, `find_leads`, `get_lead`, `save_lead`, `merge_leads`, `import_leads`, `draft_outreach`, `skip_outreach`, `send_outreach` (previews first), `log_call`, `save_outreach_profile`, `run_outreach`, `resume_texts` |
| **library** | `get_library`, `find_library_files`, `scan_library`, `classify_library`, `update_library_labels`, `plan_library_copy`, `apply_library_plan`, `undo_library_plan` |
| **tickets** | `list_tickets`, `create_ticket`, `update_ticket`, `delete_ticket` |
| **records** | `get_activity`, `get_usage` |

\* exists today.

Some clients load every tool up front, which makes them slower and worse at choosing. `--groups
start,sources,posts,schedule,publish` limits what is offered, and the Assistant page writes the setup text with the
ticked groups.

### What stays with the person

Each is left out on purpose:

- Signing up, signing in and out, and the assistant's own switches.
- Entering platform app keys, and pressing Allow on a platform's sign-in page. `connect_account` gives the address;
  the person finishes it.
- Raising the daily limit on paid X reads (real money per read).
- Webhook, sign-in callback and phone-page addresses. Other machines call these.

## Phases

Each phase lands on its own and is useful on its own. Each ends with its gates in `run_all_gates.py`.

### Phase 0: the connection

- New `assistant_api.py`: the key file, the request check, the switches, and JSON answers.
- `_auth_and_timer` accepts the key for the local user. Activity rows made this way say "via assistant" and the tool.
- `insights_mcp.py`: split into a small protocol file, an HTTP client and one file per tool group. The six existing
  tools keep their names and behaviour; `update_draft` stays as an alias.
- Assistant page, with ready-to-paste setup for Claude Code, Claude Desktop and Codex with the real
  paths filled in, and a **Test connection** button.
- Listen on `127.0.0.1` with the debugger off by default. A setting turns on the home network for the TikTok phone
  page, which needs it. This is worth doing even without the assistant work, before other people install the app.
- `get_overview`, `list_accounts`, `get_job`.

Done when: a fresh client connects with the pasted text alone, and a call with a wrong key, through a tunnel header,
or from another computer is refused.

### Phase 1: publish safely

- New `publish_attempts` table. One function, used by every publish path, claims a target in a single
  `BEGIN IMMEDIATE` transaction (the pattern `claim_outreach_message` already uses), calls the platform, then records
  the outcome.
- A claim left open by a crash or timeout becomes **unknown**. It is never retried automatically.
- The assistant cannot publish to a target that already went out unless it passes `post_again`. People keep the
  button they have; only a second press while the first is still running is refused.
- Publishing a card that is queued uses up its queue entry.
- `preview_publish`, `publish_post`, `get_publish_status`, `retry_failed`.
- A daily ceiling on posts published now by the assistant, 20 to start, set on the Assistant page.

Done when: two publishes fired at the same moment, a retry after a forced timeout, and "post now" racing the worker
each put exactly one post out, against fake platforms. Then one real post per connected platform, by the owner.

### Phase 2: scheduling

- `schedule_posts` takes a card and either `next_slot` or an exact time, per target if wanted.
- An exact time is stored **pinned**, so nothing moves it. Needs `pinned` on the queue and edit routes, and a label
  on the Schedule page other than "From your plan".
- Scheduling checks at once what would fail later: no connected account, Instagram without media, YouTube without a
  video, copy over the limit, a daily limit already full.
- `list_schedule` reports missed and failed posts with the reason. It also says the app must be open at posting time:
  a post more than 10 minutes late moves to a later slot instead of going out.
- `move_scheduled`, `reorder_schedule`, `unschedule`, `get_posting_times`, `set_posting_times`. Changing posting
  times answers with how many queued posts moved.

Done when: a pinned post keeps its time through a slot change, a limit change, an early post and a failure
elsewhere in the queue.

### Phase 3: everything that makes a post

- Sources, post options, media from a local file (type checked by content, images, video and documents only),
  articles, brand, strategy and month plan, graphics, videos and clips, phone list, thumbnails, briefs, prompts.
- The redirect-only actions answer in JSON for the assistant and are unchanged for the browser.
- JSON versions of the pages that have none, built from chosen fields rather than the page's raw data, so nothing
  private slips out.

Done when: from an empty month, an assistant can read a podcast episode, fill and write the month, attach graphics,
and approve it, with no click in the app.

### Phase 4: results, library, tickets, records

- Results and best times, library scan to apply and undo, tickets, activity and usage.
- `apply_library_plan` copies real files, so it always previews first and keeps the app's own undo.

### Phase 5: people

- Inbox and outreach tools, behind **Message people**.
- `outreach_sender` gets a named second way in: a key request, with the switch on, for the exact text previewed. All
  its rules stay as they are: consent, texting hours, opt-outs, daily caps, newer-message check.
- The worker still never sends.

Done when: each existing sender refusal also refuses the assistant, and a DM containing instructions cannot cause a
send while the switch is off.

### Phase 6: proof of "everything", and docs

- **Coverage gate.** Every route in the app must be named by a tool or be on the "stays with the person" list with a
  reason. A new route that is neither fails the gate. This is what keeps "the LLM can drive all of it" true later. The
  gate is added in Phase 0 with a shrinking "not yet" list, and that list must be empty here.
- README section rewritten, `.mcp.json.example` updated, example requests per group.
- A run through Claude Code, Claude Desktop and Codex with a scripted set of requests.

## Gates

One script, `scripts/check_assistant.py`, with a section per line:

| Section | Proves |
|---|---|
| `auth` | wrong key, forwarded header, foreign host and another computer are refused; no login cookie is set; the key appears in no log or tool answer |
| `switches` | each switch blocks its tools on the server; Pause stops all changes; no tool can change a switch |
| `once` | concurrent and repeated publishes send one post; a crash leaves "unknown" |
| `confirm` | a stale, altered, expired or reused code is refused |
| `schedule` | pinned times hold; zones convert; past times and impossible posts are refused up front |
| `cards` | every edit reaches the whole card |
| `people` | every sender rule still refuses; the switch is off by default |
| `outside` | outside text is labelled in every tool that returns it |
| `coverage` | every route is accounted for |
| `offline` | the six original tools work with the app closed; the rest say what to do |

Existing text that must change with it: the `SUB_MCP_OK` gate asserts that the server cannot publish, and the README
and server instructions say the same. They change in Phase 1, together with the behaviour.

## Order and size

0, 1 and 2 first, in that order: after them an assistant can write, schedule and publish safely, which is most of the
value. Phase 3 is the largest and can land one group at a time. 4 and 5 are independent of each other. 6 closes it.

Phases 0 to 2 touch `insights_web.py`, `database.py` and the Schedule page, which other branches also edit, so they
should merge quickly rather than sit.

## Decisions

The owner went ahead with the recommended answers on 2026-12-31. All three are built.

1. **Message people starts off?** Recommended: yes, one press to turn on.
2. **Should a time a person picks by hand in Compose or Schedule also be pinned?** Recommended: yes, it is the same
   surprise. It changes what people see (pinned posts cannot be dragged), so it is listed here rather than slipped in.
3. **Daily ceiling of 20 for "publish now" by the assistant?** Recommended: yes. Scheduled posts keep their own
   daily limits.

## Later, not in this plan

A remote address, sign-in for each person, and LLMs that run in a browser. The tools would carry over; only the way in
would change.
