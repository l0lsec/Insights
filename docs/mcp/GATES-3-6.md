# Gates: an assistant can drive all of Insights (phases 3 to 6)

OWNS: assistant_api.py, assistant_create.py, assistant_manage.py, assistant_specs.py, assistant_tools.py, insights_mcp.py, insights_web.py, database.py, outreach_sender.py, templates/assistant.html, scripts/**, docs/mcp/**, README.md

Scope: phases 3 to 6 of PLAN.md: tools for everything that makes a post, for results, library, tickets and records, and for messages to people, with a check that no route was forgotten. Run from the repository root with the project's Python on PATH as `python`.

- [x] G1: sources, articles, posts and every post option can be made, changed and read, whole cards at a time, from local files too
  CHECK: python scripts/check_assistant_more.py make
  EXPECT: ASSISTANT_MAKE_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_MAKE_OK

- [x] G2: from an empty month an assistant saves a strategy, fills the month, hands in its own words and approves them onto the schedule, without the paid model writing them
  CHECK: python scripts/check_assistant_more.py plan
  EXPECT: ASSISTANT_PLAN_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_PLAN_OK

- [x] G3: brands, graphics, videos, the phone list, thumbnails, briefs and prompts work through their tools, and a picture comes back as a picture
  CHECK: python scripts/check_assistant_more.py studio
  EXPECT: ASSISTANT_STUDIO_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_STUDIO_OK | 2026-12-31 22:39:07,248 [INFO] 127.0.0.1 - - [31/Dec/2026 22:39:07] "POST /assistant/tool/preview_graphic HTTP/1.1" 200 -

- [x] G4: results, the library from scan to undo, tickets, activity and usage work through their tools
  CHECK: python scripts/check_assistant_more.py manage
  EXPECT: ASSISTANT_MANAGE_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_MANAGE_OK

- [x] G5: messages to people need their own switch, which starts off, and go out only as previewed; every rule of the sender still refuses
  CHECK: python scripts/check_assistant_more.py people
  EXPECT: ASSISTANT_PEOPLE_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_PEOPLE_OK

- [x] G6: nothing is deleted without showing what first; deleting, spending and messaging each stop at their switch for every tool that does them
  CHECK: python scripts/check_assistant_more.py limits
  EXPECT: ASSISTANT_LIMITS_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_LIMITS_OK

- [x] G7: text written by others is labelled wherever a tool returns it, and no tool returns a token, key or password
  CHECK: python scripts/check_assistant_more.py outside
  EXPECT: ASSISTANT_OUTSIDE_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_OUTSIDE_OK

- [x] G8: every tool is called at least once by a check, its description and schema match what it takes, and groups limit what is offered
  CHECK: python scripts/check_assistant_more.py offer
  EXPECT: ASSISTANT_OFFER_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=offer: 129 tools in 20 groups, each called by a check | ASSISTANT_OFFER_OK

- [x] G9: no route is left on the not-yet list
  CHECK: python scripts/check_assistant.py coverage
  EXPECT: , 0 not yet
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=coverage: 322 routes; 275 done by 121 tools, 0 not yet | ASSISTANT_COVERAGE_OK

- [x] G10: the earlier phases still hold, the README names every tool, and the plan says what is built
  CHECK: python scripts/check_assistant.py docs
  EXPECT: ASSISTANT_DOCS_OK
  EVIDENCE: exit=0; shell=/bin/sh; cwd=.; path=e3672a56ec3f/29 entries; output=ASSISTANT_DOCS_OK

- [x] G11: nothing else broke: every gate registered in scripts/run_all_gates.py passes and none is unregistered
  EVIDENCE: 2026-12-31: all 248 registered gates passed on the finished code, 8 at a time, each with its own temporary folder; gate_inventory_problems() returned nothing.

- [x] G12: the Assistant page's new switches and group picker work in a real browser at desktop and phone width
  EVIDENCE: 2026-12-31, built-in browser, desktop and 375 px: five switches, Message people off at first and saving when pressed; unticking groups rewrote the setup text, ticking all again removed --groups, and the last group could not be unticked and said why. No console errors, no sideways scrolling.

- [x] G13: a real LLM client fills part of a month with its own words, approves it, and answers from results, against fake platforms
  EVIDENCE: 2026-12-31: Claude Code (claude-sonnet-5-5) with the page's own setup text read the results, filled January 2027 with 3 ideas of its own, wrote 2 in the brand's voice and approved only those (4 pinned posts on 2 platforms), and deleted one draft after seeing it, in 21 s. The app's own AI was rigged to fail if called, and was not. It also showed that post times came back in UTC next to local hours; fixed and checked in G4.
