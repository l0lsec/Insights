# Gates: an assistant can write, schedule and publish (phases 0 to 2)

OWNS: assistant_api.py, assistant_tools.py, insights_mcp.py, insights_web.py, database.py, social_publisher.py, templates/assistant.html, templates/base.html, templates/schedule.html, templates/tiktok.html, scripts/**, docs/mcp/**, README.md, .env.example, .gitignore, .mcp.json.example

Scope: phases 0 to 2 of PLAN.md: a local connection with switches, publishing that can never repeat by accident, and scheduled times that hold. Run from the repository root with the project's Python on PATH as `python`.

- [x] G1: only the right key, from this computer, not through a tunnel and not from a browser, reaches the tools; no login cookie comes back; the key is readable by its owner only and appears in no answer
  CHECK: python scripts/check_assistant.py auth
  EXPECT: ASSISTANT_AUTH_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_AUTH_OK

- [x] G2: each switch blocks its own tools on the server, Pause stops every change including drafts, and no tool can change a switch
  CHECK: python scripts/check_assistant.py switches
  EXPECT: ASSISTANT_SWITCHES_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_SWITCHES_OK

- [x] G3: two publishes at once, a publish racing the worker, a retry after no answer and a restart mid-post each send one post; a queued post published now leaves the queue
  CHECK: python scripts/check_assistant.py once
  EXPECT: ASSISTANT_ONCE_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=2026-12-31 22:11:51,696 [ERROR] Scheduled post 7 to Work failed permanently: LinkedIn did not answer, so this may already be posted. Look there before you try again. | 2026-12-31 22:11:51,819 [WARNING] Scheduled post 9 to Work failed (HTTPS

- [x] G4: what goes out is what was previewed: a stale, unknown, expired or changed code posts nothing, a repeated code reports the first result, and the daily ceiling holds
  CHECK: python scripts/check_assistant.py confirm
  EXPECT: ASSISTANT_CONFIRM_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_CONFIRM_OK

- [x] G5: a picked time holds through a slot change, a limit change, an early post and a failure; zones convert; past times and impossible posts are refused before anything is queued
  CHECK: python scripts/check_assistant.py schedule
  EXPECT: ASSISTANT_SCHEDULE_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_SCHEDULE_OK | 2026-12-31 22:11:50,087 [INFO] Post 4 missed window by 120 min, rescheduled (retry 1/5, 3 posts redistributed)

- [x] G6: a real MCP client process over stdio, talking to a real running app, goes from draft to scheduled to published, and acts on whole cards
  CHECK: python scripts/check_assistant.py client
  EXPECT: ASSISTANT_CLIENT_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=2026-12-31 22:11:51,044 [INFO] 127.0.0.1 - - [31/Dec/2026 22:11:51] "POST /assistant/tool/publish_post HTTP/1.1" 200 - | 2026-12-31 22:11:51,851 [INFO] 127.0.0.1 - - [31/Dec/2026 22:11:51] "POST /assistant/tool/get_publish_status HTTP/1.1" 

- [x] G7: with the app closed the six original tools work and every other tool says to start Insights
  CHECK: python scripts/check_assistant.py offline
  EXPECT: ASSISTANT_OFFLINE_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_OFFLINE_OK

- [x] G8: the Assistant page shows working setup text with real paths, the switches, recent actions and a connection test that runs the real server
  CHECK: python scripts/check_assistant.py page
  EXPECT: ASSISTANT_PAGE_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_PAGE_OK | 2026-12-31 22:11:52,145 [INFO] 127.0.0.1 - - [31/Dec/2026 22:11:52] "POST /assistant/tool/get_overview HTTP/1.1" 200 -

- [x] G9: the app listens on this computer only, with the debugger off, unless a setting says otherwise
  CHECK: python scripts/check_assistant.py host
  EXPECT: ASSISTANT_HOST_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_HOST_OK

- [x] G10: every route is a tool, stays with the person for a written reason, or is on the not-yet list, and a new route fails until it is placed
  CHECK: python scripts/check_assistant.py coverage
  EXPECT: ASSISTANT_COVERAGE_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=coverage: 321 routes; 47 done by 15 tools, 228 not yet | ASSISTANT_COVERAGE_OK

- [x] G11: the README, setup example and plan say what the tools really do, and no new file holds an em or en dash
  CHECK: python scripts/check_assistant.py docs
  EXPECT: ASSISTANT_DOCS_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_DOCS_OK

- [x] G12: nothing else broke: every gate registered in scripts/run_all_gates.py passes, and its inventory check finds nothing unregistered (run several at a time, each with its own temporary folder; CI runs the same list in order)
  EVIDENCE: 2026-12-31: all 240 registered gates passed on the finished code, 8 at a time, each with its own temporary folder; gate_inventory_problems() returned nothing. Two gates that count code sites were updated for the merged publish path and the new re-timing helper.

- [x] G13: the Assistant page and the changed Schedule page work in a real browser, at desktop and phone width
  EVIDENCE: 2026-12-31, built-in browser, desktop and 375 px: setup picker, Test connection ("It works"), Pause with its banner, a bad and a good daily limit, recent actions; on Schedule a picked time showed "Keeps its time" and stopped being draggable, and "Use the next free time" put it back. No console errors, no sideways scrolling.

- [x] G14: a real LLM client (Claude Code) connects with the page's own setup values and drafts, schedules and publishes against fake platforms
  EVIDENCE: 2026-12-31: Claude Code (claude-sonnet-5-5) with the page's own setup text, asked in plain words, saved 2 drafts, scheduled one for 9:30 three days out on 2 platforms (pinned), and published the other to 2 fake platforms, one attempt each, in 10 s.

- [ ] G15: one real post per connected platform goes out through the assistant
  EVIDENCE: pending

ABANDON: G15 a real public post is the owner's to make; handed over in the final report
