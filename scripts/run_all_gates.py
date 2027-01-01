"""Run every completion gate in the repository, and fail if one is unaccounted for.

This is the single entry point for both a local run and CI, so the two cannot
drift apart:

    python scripts/run_all_gates.py

It runs the multi-account gates (defined once, in run_account_gates.py) and the
Content Library gates, each in its own process. A gate passes only if it exits 0
AND prints its own OK token, which is what stops a gate that quietly did nothing
from reading as a pass.

It also checks the gates themselves. Every scripts/check_*.py must be registered
here or listed in NOT_GATES with a reason. A check that exists but is not
registered is worse than no check, because it looks like coverage, so adding one
without wiring it in fails the run instead of being silently skipped.
"""

import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from run_account_gates import GATES as ACCOUNT_GATES, run_gate  # noqa: E402

# Each gate: the file, the token it must print, the claim it makes, and
# optionally the arguments that select one section of a script holding several.
# The multi-account gates in run_account_gates.py are plain three-item entries.
LIBRARY_GATES = [
    ("check_regressions.py", "REGRESSIONS_OK",
     "the Content Library lifecycle (scan, classify, plan, apply, undo) holds"),
    ("check_relabel_persist.py", "RELABEL_PERSIST_OK",
     "a relabel is written through and reads back"),
    ("check_relabel_pinned.py", "RELABEL_PINNED_OK",
     "a hand-set label survives later classification"),
    ("check_review_queue.py", "REVIEW_QUEUE_OK",
     "the review queue flags the labels most likely to be wrong"),
    ("check_ui_wiring.py", "UI_WIRING_OK",
     "the Library page exposes its review and correction controls"),
    ("check_accuracy_audit.py", "ACCURACY_AUDIT_OK",
     "the committed accuracy report is a real, self-consistent sample"),
]

# The Compose page's gates. Several scripts hold more than one gate and pick one
# by argument, each printing its own token, so one file appears once per section.
# Two of them run the page's JavaScript through node, so CI installs it.
COMPOSE_GATES = [
    ("check_bulk_platform.py", "SINGLE_CARD_GUARD_OK",
     "ticking one platform and queueing a whole card behave as pinned",
     ("guard",)),
    ("check_bulk_platform.py", "BULK_ADD_OK",
     "bulk Add Platform keeps each card's copy, image and brief intact",
     ("add",)),
    ("check_bulk_platform.py", "BULK_QUEUE_OK",
     "bulk add and queue give each row its own slot and leave the rest alone",
     ("queue",)),
    ("check_bulk_platform.py", "BULK_SELECT_OK",
     "bulk add resolves cards the way the page does and refuses bad requests",
     ("select",)),
    ("check_bulk_platform.py", "BULK_REMOVE_OK",
     "bulk Remove Platform keeps queued, published and only-platform rows unless told otherwise",
     ("remove",)),
    ("check_bulk_platform.py", "BULK_REMOVE_SELECT_OK",
     "bulk remove resolves cards the way the page does and refuses bad requests",
     ("removeselect",)),
    ("check_bulk_platform_ui.py", "BULK_PLATFORM_UI_OK",
     "the Compose page exposes Add and Remove Platform and binds them to their endpoints",
     ("wiring",)),
    ("check_bulk_platform_ui.py", "COMPOSE_JS_SYNTAX_OK",
     "every inline script on the Compose page parses",
     ("syntax",)),
    ("check_compose_js.py", "COMPOSE_JS_NO_DUPES_OK",
     "no function on the Compose page is declared twice",
     ("duplicates",)),
    ("check_compose_js.py", "REFRESH_CARD_OK",
     "refreshCard redraws, drops an emptied card or one the filters no longer match, under node",
     ("refreshcard",)),
    ("check_queue_filter.py", "QUEUE_FILTER_ROUTE_OK",
     "the card route says whether a card still matches the filters, exactly as the list decides",
     ("route",)),
    ("check_queue_filter.py", "QUEUE_FILTER_BULK_OK",
     "bulk Add to Queue sends every schedulable platform, says why one failed, and re-checks each card",
     ("bulk",)),
    ("check_queue_filter.py", "QUEUE_FILTER_RECHECK_OK",
     "a card the filters no longer match leaves the list with the counts and Load more kept in step",
     ("recheck",)),
    ("check_compose_js.py", "BULK_TOTALS_OK",
     "the bulk result's batch totals sum correctly in both directions, under node",
     ("totals",)),
]

# Video posting. One script holds a gate per claim and picks one by argument,
# each printing its own token. They use fake platform clients and a real local
# HTTP server, so nothing posts anywhere. Two of them need ffmpeg/ffprobe to
# make and read a real MP4, so CI installs it.
VIDEO_GATES = [
    ("check_video.py", "VIDEO_SCHEMA_OK",
     "a video persists on a saved post, upgrades an old database, and groups cards",
     ("schema",)),
    ("check_video.py", "VIDEO_ROUTER_OK",
     "the shared publisher hands a video to each platform's video method",
     ("router",)),
    ("check_video.py", "VIDEO_LINKEDIN_OK",
     "LinkedIn gets the exact bytes in ordered parts and never degrades to a text post",
     ("linkedin",)),
    ("check_video.py", "VIDEO_TWITTER_OK",
     "X gets the exact bytes in segments and asks for a reconnect without media.write",
     ("twitter",)),
    ("check_video.py", "VIDEO_THREADS_OK",
     "Threads waits for FINISHED before publishing a video; the image path is unchanged",
     ("threads",)),
    ("check_video.py", "VIDEO_FACEBOOK_OK",
     "Facebook posts a video by file_url and a video beats an image",
     ("facebook",)),
    ("check_video.py", "VIDEO_INSTAGRAM_OK",
     "an Instagram card with a video publishes as a Reel and needs no image",
     ("instagram",)),
    ("check_video.py", "VIDEO_ROUTES_OK",
     "the video route attaches, replaces and clears across a whole card and refuses unsafe URLs",
     ("routes",)),
    ("check_video.py", "VIDEO_FANOUT_OK",
     "post-now, post-to-all and the schedule queue each deliver the video",
     ("fanout",)),
    ("check_video.py", "VIDEO_COPY_OK",
     "ticking a platform and bulk Add Platform copy the video and keep one card",
     ("copy",)),
    ("check_video.py", "VIDEO_COMPAT_OK",
     "a real MP4 is probed and each platform's limits hold at the boundary",
     ("compat",)),
    ("check_video.py", "VIDEO_DOWNLOAD_OK",
     "the downloader streams within its cap and refuses unsafe URLs at every hop",
     ("download",)),
    ("check_video.py", "VIDEO_UI_OK",
     "the Compose card and schedule page show video, and the page functions run",
     ("ui",)),
    ("check_video.py", "VIDEO_NEWPOST_OK",
     "a new post takes a video, refuses an unusable one before creating anything",
     ("newpost",)),
    ("check_video.py", "VIDEO_REELOPTS_OK",
     "a Reel's cover frame and collaborators are stored, validated and sent when it publishes",
     ("reelopts",)),
]

# Writing a post by hand, and the model adapters behind generation. One script,
# one gate per claim, picked by argument. They use fake clients and no keys, and
# the wiring gates read the rendered Compose page, one under node.
MANUAL_POST_GATES = [
    ("check_manual_posts.py", "MANUAL_POSTS_ROUTE_OK",
     "a hand-written post writes one row per ticked account, shows as one card, and refusals write nothing",
     ("route",)),
    ("check_manual_posts.py", "MANUAL_POSTS_WIRING_OK",
     "the Write Manually tab is first and default, hides the model controls, and is bound to its endpoint",
     ("wiring",)),
    ("check_manual_posts.py", "MANUAL_POSTS_TARGETS_OK",
     "the composer builds the accounts and platforms the server expects, under node",
     ("targets",)),
    ("check_manual_posts.py", "MANUAL_POSTS_VIDEO_OK",
     "the Write Manually tab attaches a video (file or URL, never both), sends it instead of the image, and the route takes it",
     ("video",)),
    ("check_manual_posts.py", "LLM_ADAPTERS_OK",
     "GPT-6 and Claude 5 requests are translated, older models pass through, and prices resolve",
     ("llm",)),
]

# The accounts and cross-posting JavaScript, run under node rather than read. The
# markup gate in ACCOUNT_GATES only proves the controls exist; these prove what
# they send and what they tell the user, including on every failure path.
ACCOUNT_JS_GATES = [
    ("check_accounts_js.py", "COMPOSE_ACCOUNTS_JS_OK",
     "the Compose cross-posting controls send the right account and report each target honestly",
     ("compose",)),
    ("check_accounts_js.py", "ACCOUNTS_PAGE_JS_OK",
     "the accounts page's default, rename and disconnect controls behave, including on failure",
     ("accounts",)),
    ("check_accounts_js.py", "ACCOUNTS_JS_SYNTAX_OK",
     "every inline script on the accounts page parses",
     ("syntax",)),
]

# The schedule queue shows one row for a post that goes to several platforms.
# One script, one gate per claim, picked by argument. Fake clients, no keys; the
# JavaScript ones lift the page's own functions and run them under node.
QUEUE_GATES = [
    ("check_schedule_times.py", "SCHEDULE_TIMES_OK",
     "a time picked on Compose, Article or Schedule is the local time the post is due, and one that has passed is refused under the field",
     ("times",)),
    ("check_schedule_times.py", "UNSAVED_EDIT_OK",
     "an edited post that fails to save keeps the new words and can be sent again",
     ("edit",)),
    ("check_queue_groups.py", "QUEUE_GROUP_OK",
     "queue entries that are one post collapse; a different moment, copy, image, state or repost does not",
     ("group",)),
    ("check_queue_groups.py", "QUEUE_PAGE_OK",
     "the schedule page and its JSON draw one row per post, carry every member id, and count honestly",
     ("page",)),
    ("check_queue_groups.py", "QUEUE_ORDER_OK",
     "drag-reorder and move to top or bottom never split a post that goes to several platforms",
     ("order",)),
    ("check_queue_groups.py", "QUEUE_EDIT_OK",
     "editing a collapsed row's time moves every platform and nothing outside it",
     ("edit",)),
    ("check_queue_groups.py", "QUEUE_PARITY_OK",
     "the server-rendered queue rows and the script-redrawn rows are identical, under node",
     ("parity",)),
    ("check_queue_groups.py", "QUEUE_JS_OK",
     "a collapsed row's Post Now, Cancel, Retry, Delete, Edit and bulk actions reach every platform, under node",
     ("js",)),
    ("check_queue_groups.py", "QUEUE_SYNTAX_OK",
     "every inline script on the schedule page parses and none is declared twice",
     ("syntax",)),
    ("check_queue_groups.py", "QUEUE_SEARCH_OK",
     "searching the queue finds a post by its words, keeps every platform of it, honours the other filters, and drops stale answers, under node",
     ("search",)),
]

# Loading the rest of the Compose list: the route's batch size, and the Load more,
# Load all and scroll-loading controls, the latter run under node against a fake
# DOM, a fake paging server and a fake IntersectionObserver.
PAGING_GATES = [
    ("check_compose_paging.py", "PAGING_ROUTE_OK",
     "the list route takes a batch size and paging covers each matching card exactly once",
     ("route",)),
    ("check_compose_paging.py", "PAGING_WIRING_OK",
     "the Compose list has Load more, Load all and the scroll switch, and the script redraws them identically",
     ("wiring",)),
    ("check_compose_paging.py", "PAGING_LOADALL_OK",
     "Load all pages through the filtered set, can be stopped, survives failure and stale filters, under node",
     ("loadall",)),
    ("check_compose_paging.py", "PAGING_SCROLL_OK",
     "scrolling loads the next page once at a time, is switchable, and pauses after a failure, under node",
     ("scroll",)),
]

# Instagram collaborators and Reel people-tags. One script, one gate per claim,
# picked by argument. The client ones replace `requests` with a recorder and read
# the HTTP the client would send; the rest drive the real routes, database and
# publisher with a recording client. Nothing posts anywhere. Two run the pages'
# JavaScript under node.
IG_PEOPLE_GATES = [
    ("check_ig_people.py", "IG_PEOPLE_CLIENT_OK",
     "collaborators and Reel tags reach Instagram's request exactly as entered, on a reel, an image and a carousel",
     ("client",)),
    ("check_ig_people.py", "IG_PEOPLE_NONE_OK",
     "a post with no collaborators or tags sends the same requests as before they existed",
     ("none",)),
    ("check_ig_people.py", "IG_PEOPLE_REFUSE_OK",
     "a bad handle or too many collaborators is refused before any request or row is made",
     ("refuse",)),
    ("check_ig_people.py", "IG_PEOPLE_REJECT_OK",
     "Instagram rejecting a collaborator fails the post naming them, publishes nothing, and is not retried without them",
     ("reject",)),
    ("check_ig_people.py", "IG_PEOPLE_PERSIST_OK",
     "the new columns migrate an old database, the routes round-trip, and a card's people stay together",
     ("persist",)),
    ("check_ig_people.py", "IG_PEOPLE_PUBLISH_OK",
     "Post now, the whole-card publish and the scheduler each deliver a post's collaborators and tags",
     ("publish",)),
    ("check_ig_people.py", "IG_PEOPLE_UI_OK",
     "Write Manually, the card and the schedule page show the people controls, the invite copy and a queued post's people",
     ("ui",)),
    ("check_ig_people.py", "IG_PEOPLE_JS_OK",
     "the Compose page's people functions send what the server expects, show a refusal and follow the format, under node",
     ("js",)),
    ("check_ig_people.py", "IG_PEOPLE_QUEUE_OK",
     "the server-rendered queue row and the script redraw show the same collaborators and tags, under node",
     ("queue",)),
]

# Find & Replace results on Compose: "Go to post" and the result's actions menu.
# One script, one gate per claim, picked by argument. Three run the page's own
# functions under node against a fake page; the others drive the real routes.
FIND_RESULTS_GATES = [
    ("check_find_results.py", "FIND_RESULTS_ROUTE_OK",
     "each search result says where its card sits in the list, and the list pages it exactly there",
     ("route",)),
    ("check_find_results.py", "FIND_RESULTS_WIRING_OK",
     "a result has Go to post and a menu of the card's actions, bound to declared functions, under node",
     ("wiring",)),
    ("check_find_results.py", "FIND_JUMP_OK",
     "Go to post pages only as far as the card, waits for a load in flight, and says when it is not there, under node",
     ("jump",)),
    ("check_find_results.py", "FIND_ACTIONS_OK",
     "a result's delete, used, post, schedule and queue reach the whole card and keep page and results in step, under node",
     ("actions",)),
    ("check_find_results.py", "FIND_ACTIONS_SERVER_OK",
     "the result actions' requests reach every row of the card on the real routes",
     ("server",)),
]

# A LinkedIn post's link sent as its first comment. One script, one gate per claim,
# picked by argument. The client one reads the HTTP the client would send; the rest
# drive the real routes, database, publisher and scheduler entry point with a
# recording LinkedIn client, and two read the rendered pages or run the page's
# functions under node. Nothing posts anywhere.
LINK_COMMENT_GATES = [
    ("check_link_comment.py", "LINK_COMMENT_CLIENT_OK",
     "the LinkedIn comment request is the documented one, each refusal is explained, and only 404 and 429 are tried again",
     ("client",)),
    ("check_link_comment.py", "LINK_COMMENT_SPLIT_OK",
     "taking links out of a post moves every one in order and leaves the rest of the copy as written",
     ("split",)),
    ("check_link_comment.py", "LINK_COMMENT_PUBLISH_OK",
     "a LinkedIn text, image or video post goes out without its link and the link follows once as the first comment",
     ("publish",)),
    ("check_link_comment.py", "LINK_COMMENT_OFF_OK",
     "a post that does not use the first comment makes the same LinkedIn calls and returns the same result as before",
     ("off",)),
    ("check_link_comment.py", "LINK_COMMENT_FAILURE_OK",
     "a refused comment never fails or repeats the post, and the reason and link are kept on the row",
     ("failure",)),
    ("check_link_comment.py", "LINK_COMMENT_REFUSE_OK",
     "a post that cannot carry its comment is refused before anything is sent, and a post with no link just posts",
     ("refuse",)),
    ("check_link_comment.py", "LINK_COMMENT_RETRY_OK",
     "retrying a failed comment sends only the comment, as the row's own account, and never twice",
     ("retry",)),
    ("check_link_comment.py", "LINK_COMMENT_PERSIST_OK",
     "the new columns upgrade an old database, the setters round-trip, and post choice beats account beats off",
     ("persist",)),
    ("check_link_comment.py", "LINK_COMMENT_ROUTES_OK",
     "the card and account routes set only what they should, refuse bad input unwritten, and a ticked LinkedIn target inherits the choice",
     ("routes",)),
    ("check_link_comment.py", "LINK_COMMENT_PATHS_OK",
     "Post now, the whole-card publish and the scheduler each move the link and report a lost comment without failing the post",
     ("paths",)),
    ("check_link_comment.py", "LINK_COMMENT_UI_OK",
     "the Compose card and the Accounts page show the choice, the failure with Retry and the posted note, only where they apply",
     ("ui",)),
    ("check_link_comment.py", "LINK_COMMENT_JS_OK",
     "the page's link-comment functions send what the routes expect and announce a lost comment, under node",
     ("js",)),
    ("check_link_comment.py", "LINK_COMMENT_DOCS_OK",
     "the README documents the feature, its routes and the permission it needs",
     ("docs",)),
    ("check_link_comment.py", "LINK_COMMENT_REGISTERED_OK",
     "every section of the link-comment check is registered here under its token",
     ("registered",)),
    ("check_link_reply.py", "LINK_REPLY_CLIENT_OK",
     "a Threads reply names reply_to_id and an X reply names in_reply_to_tweet_id, untrimmed, and neither goes out without a target",
     ("client",)),
    ("check_link_reply.py", "LINK_REPLY_PUBLISH_OK",
     "a Threads or X post goes out without its link and the link follows once as a reply to it, as the post's account",
     ("publish",)),
    ("check_link_reply.py", "LINK_REPLY_FAILURE_OK",
     "a refused, exploding or id-less reply never fails or repeats the post, and the reason and link are kept on the row",
     ("failure",)),
    ("check_link_reply.py", "LINK_REPLY_BLOCK_OK",
     "a permission refusal keeps the account's next links in the post until a retry posts, the setting is saved or it is reconnected",
     ("block",)),
    ("check_link_reply.py", "LINK_REPLY_REFUSE_OK",
     "a reply longer than the platform takes, or a post left with no words, is refused before anything is sent",
     ("refuse",)),
    ("check_link_reply.py", "LINK_REPLY_RETRY_OK",
     "retrying a failed reply sends only the reply, for the named platform, as the row's own account, and never twice",
     ("retry",)),
    ("check_link_reply.py", "LINK_REPLY_ROUTES_OK",
     "the card route sets one platform's rows, ticking inherits per platform, the account route takes Threads and X, and the reply reconnect adds one scope",
     ("routes",)),
    ("check_link_reply.py", "LINK_REPLY_UI_OK",
     "a Threads or X card has its own control in reply words, kept and blocked notes, and the Accounts page offers the switch and the reconnect",
     ("ui",)),
    ("check_link_reply.py", "LINK_REPLY_JS_OK",
     "the page's link functions save and retry per platform and put a lost reply on that platform's box, under node",
     ("js",)),
    ("check_link_reply.py", "LINK_REPLY_DOCS_OK",
     "the README documents the first reply, the Threads permission and the block",
     ("docs",)),
    ("check_link_reply.py", "LINK_REPLY_REGISTERED_OK",
     "every section of the link-reply check is registered here under its token",
     ("registered",)),
]

# Outreach: leads, texts and calls. One script, one gate per claim, picked by
# argument. Twilio is a scripted fake standing in for `requests` and the model is
# a scripted fake, so nothing is sent. One runs the page's script under node.
OUTREACH_GATES = [
    ("check_outreach.py", "OUTREACH_SCHEMA_OK",
     "the outreach tables upgrade an old database, one identity is one lead, one open item per lead, a Twilio id is stored once",
     ("schema",)),
    ("check_outreach.py", "OUTREACH_IMPORT_OK",
     "a Kartra export imports with per-channel consent, names its bad rows, and a re-import never clears an opt-out",
     ("import",)),
    ("check_outreach.py", "OUTREACH_GUARDS_OK",
     "Send refuses on the server without consent, after an opt-out, outside the lead's hours, over 3 contacts a day or with a foreign link",
     ("guards",)),
    ("check_outreach.py", "OUTREACH_IDEMPOTENT_OK",
     "a double press or two racing tabs send a draft once",
     ("idempotent",)),
    ("check_outreach.py", "OUTREACH_AMBIGUOUS_OK",
     "a send Twilio did not confirm is never resent and is settled from Twilio's records; carrier blocks pause texting",
     ("ambiguous",)),
    ("check_outreach.py", "OUTREACH_WORKER_OK",
     "the outreach worker reads replies and drafts, and has no way to send",
     ("worker",)),
    ("check_outreach.py", "OUTREACH_INBOUND_OK",
     "replies are read across pages once; STOP opts out and START undoes it; strangers wait to be linked",
     ("inbound",)),
    ("check_outreach.py", "OUTREACH_SIGNATURE_OK",
     "Twilio webhook signatures validate, and a tampered request does not",
     ("signature",)),
    ("check_outreach.py", "OUTREACH_LLM_OK",
     "drafts keep only offer links, a refusal waits for review and is retried once, and the caps stop model calls",
     ("llm",)),
    ("check_outreach.py", "OUTREACH_UI_OK",
     "the Outreach tabs render escaped, every action needs a login and the page's header, and calls move the stage",
     ("ui",)),
    ("check_outreach.py", "OUTREACH_JS_OK",
     "the Outreach page's script parses and its SMS counter agrees with the server, under node",
     ("js",)),
    ("check_outreach.py", "OUTREACH_DOCS_OK",
     "the README, .env.example and requirements describe Outreach",
     ("docs",)),
    ("check_outreach.py", "OUTREACH_REGISTERED_OK",
     "every section of the outreach check is registered here under its token",
     ("registered",)),
    ("check_outreach.py", "OUTREACH_SESSIONS_OK",
     "publishing and the outreach listener share one token refresh per platform",
     ("sessions",)),
    ("check_outreach.py", "OUTREACH_SOCIAL_CLIENTS_OK",
     "Threads, Instagram, Facebook and X reads and replies are the documented requests; X's refusal gives an open-on-X link",
     ("social_clients",)),
    ("check_outreach.py", "OUTREACH_LISTENER_OK",
     "the listener reads conversations on the owner's posts, drafts in-thread replies and writes nothing",
     ("listener",)),
    ("check_outreach.py", "OUTREACH_SOCIAL_SEND_OK",
     "a social reply goes out once in-thread and refuses without a target, after an opt-out or with a foreign link",
     ("social_send",)),
    ("check_outreach.py", "OUTREACH_ENGAGE_AUTH_OK",
     "engagement reconnect adds scopes while plain Connect is unchanged, and Setup shows each source",
     ("engage_auth",)),
    ("check_outreach.py", "OUTREACH_SOCIAL_UI_OK",
     "social drafts show their platform, what they answer (escaped) and a link to the original",
     ("social_ui",)),
    ("check_outreach.py", "OUTREACH_SEARCH_OK",
     "Threads keyword search stays in its budget, stores matches once and drafts only for fits",
     ("search",)),
    ("check_outreach.py", "OUTREACH_WEBHOOKS_OK",
     "the Twilio webhook takes only signed requests; the Kartra webhook needs its secret and keeps opt-outs",
     ("webhooks",)),
    ("check_outreach.py", "OUTREACH_STARTER_OK",
     "Setup creates one weekly conversation-starter brief, not auto-queued",
     ("starter",)),
    ("check_outreach.py", "OUTREACH_GENERIC_OK",
     "the shipped Outreach defaults and sources carry no business's details",
     ("generic",)),
    ("check_outreach.py", "OUTREACH_CONTEXT_OK",
     "nothing is drafted before the business context is filled in, and everything after comes from it",
     ("context",)),
    ("check_outreach.py", "OUTREACH_CONTEXT_UI_OK",
     "Setup's business context section saves and reads back, and the Queue points an owner with none to it",
     ("context_ui",)),
    ("check_outreach.py", "OUTREACH_REDACTION_OK",
     "no error shown or stored by Outreach carries an account's token, and a good redraft clears its old error",
     ("redaction",)),
]

# check_*.py files that are deliberately not gates, with the reason. Empty is the
# healthy state: a script that is not a gate should not carry the check_ prefix.
# The Inbox: one conversation per person, and Instagram and Facebook DMs.
INBOX_GATES = [
    ("check_inbox.py", "INBOX_SCHEMA_OK",
     "the inbox tables upgrade an old database, and a conversation's state follows a person who becomes a lead or merges",
     ("schema",)),
    ("check_inbox.py", "INBOX_STATE_OK",
     "inbox filters, status rules (reopen on a new message, snooze ends on time), read marks and refusals hold",
     ("state",)),
    ("check_inbox.py", "INBOX_REPLY_OK",
     "an Inbox reply goes through the Outreach sender once, with every rule, and a note sends nothing",
     ("reply",)),
    ("check_inbox.py", "INBOX_DM_READ_OK",
     "the worker reads Instagram and Facebook DMs into leads and conversations, and never sends",
     ("dm_read",)),
    ("check_inbox.py", "INBOX_DM_SEND_OK",
     "a DM matches the Send API and is refused outside Meta's 24-hour window and the other rules",
     ("dm_send",)),
    ("check_inbox.py", "INBOX_DM_AUTH_OK",
     "Reconnect with DM permissions adds messaging scopes; plain Connect and engagement are unchanged",
     ("dm_auth",)),
    ("check_inbox.py", "INBOX_CANNED_OK",
     "canned replies are created, edited and deleted with unique, validated short codes",
     ("canned",)),
    ("check_inbox.py", "INBOX_UI_OK",
     "the Inbox page renders every control wired to real endpoints, and its script parses",
     ("ui",)),
    ("check_inbox.py", "INBOX_DOCS_OK",
     "every Inbox section is registered, and the README and .env.example describe it",
     ("docs",)),
    ("check_inbox.py", "INBOX_NO_DASHES_OK",
     "the change carries no em dash",
     ("dashes",)),
]

# Running generation on a Claude or ChatGPT plan through the signed-in CLIs, and
# the MCP server Claude and Codex write drafts through. One script, one gate per
# claim, picked by argument. The CLIs are fake executables that record what they
# were given, so nothing is billed or sent; one runs the Compose picker under
# node and one talks JSON-RPC to the real server. The live checks against the
# real CLIs are scripts/live_subscription.py, outside this suite.
CONNECT_ERROR_GATES = [
    ("check_connect_errors.py", "CONNECT_ERRORS_OK",
     "a failed connection on LinkedIn, Threads, Instagram, Facebook or X says what happened, retries the same button, and a refused LinkedIn scope names its product and a LINKEDIN_SCOPES that works"),
    ("check_api_versions.py", "API_VERSIONS_OK",
     "LinkedIn's and Meta's API versions are written once and sent on every call, and a version LinkedIn retires is explained and not retried"),
]

SUBSCRIPTION_GATES = [
    ("check_subscription_llm.py", "SUB_CLAUDE_OK",
     "Claude Code runs with no tools, MCP, settings or API keys, in an empty folder, and says plainly why it failed",
     ("claude",)),
    ("check_subscription_llm.py", "SUB_CODEX_OK",
     "Codex runs read-only with its config ignored, acting tools and web search off, no API keys, and passes on the API's own error",
     ("codex",)),
    ("check_subscription_llm.py", "SUB_ROUTING_OK",
     "claude-code, codex, subscription and LLM_PROVIDER reach the CLIs with models they take, the paid paths are unchanged, and it is metered free",
     ("routing",)),
    ("check_subscription_llm.py", "SUB_STATUS_OK",
     "the status check tells installed, signed in and plan from API key for both CLIs, and Compose generation saves what the CLI wrote",
     ("status",)),
    ("check_subscription_llm.py", "SUB_UI_OK",
     "Compose offers one My subscription choice grouped by CLI, says who is signed in, and never falls back to a paid API, under node",
     ("ui",)),
    ("check_subscription_llm.py", "SUB_MCP_OK",
     "the MCP server speaks only JSON-RPC, publishes only through a running Insights, saves drafts as cards, refuses a bad batch whole and leaves queued posts alone",
     ("mcp",)),
    ("check_subscription_llm.py", "SUB_DOCS_OK",
     "the README documents both ways in, the settings, what stays on the API and the personal-use limit",
     ("docs",)),
    ("check_subscription_llm.py", "SUB_REGISTERED_OK",
     "every section of the subscription check is registered here under its token",
     ("registered",)),
    ("check_subscription_llm.py", "SUB_NODASH_OK",
     "no em dash in the files this feature added or the lines it changed",
     ("nodash",)),
]

# The UX principles (docs/UX_PRINCIPLES.md): the shared feedback pieces in
# static/insights-ui.js, and the ratchet that stops any chat adding the patterns
# they replace. One script, one gate per claim, picked by argument.
UX_GATES = [
    ("check_feedback.py", "FEEDBACK_BUTTONS_OK",
     "every page function that sends a change answers the press, and a field that saves itself says so",
     ("buttons",)),
    ("check_feedback.py", "FEEDBACK_UNDONE_OK",
     "a mark or picture drawn before the server agrees is put back, with the reason, when it refuses",
     ("undone",)),
    ("check_feedback.py", "FEEDBACK_GENERATE_OK",
     "Generate lists the steps the server is really on, to the person who started it and nobody else",
     ("generate",)),
    ("check_feedback.py", "FEEDBACK_BULK_OK",
     "a run over many posts counts, stops when told, and shows every reason once",
     ("bulk",)),
    ("check_feedback.py", "FEEDBACK_FIELDS_OK",
     "web addresses, times and lengths are checked as they are typed, against the limit that will cut them",
     ("fields",)),
    ("check_feedback.py", "FEEDBACK_SKELETONS_OK",
     "an area that loads late shows the shape of what is coming, and no loader can leave it there for ever",
     ("skeletons",)),
    ("check_feedback.py", "FEEDBACK_DRAFTS_OK",
     "Generate starts with a few drafts for each connected platform, names the total, and remembers the last set made",
     ("drafts",)),
    ("check_feedback.py", "FEEDBACK_FORM_OK",
     "Compose shows its essentials, each folded part says how it is set, and saved sources can be searched",
     ("form",)),
    ("check_ux.py", "UX_RATCHET_OK",
     "no template adds an alert, a native confirm, a toast copy, an unlabelled or untyped button, an image without alt or an inline color, and paid-off debt stays paid",
     ("ratchet",)),
    ("check_ux.py", "UX_CONTROL_OK",
     "the UX scanner finds every rule in a fixture full of violations and nothing in a clean one",
     ("control",)),
    ("check_ux.py", "UX_PRINCIPLES_OK",
     "the UX doc holds all 20 laws in order, a checklist item for each, and how to use every shared piece",
     ("principles",)),
    ("check_ux.py", "UX_CLAUDE_MD_OK",
     "CLAUDE.md sends every UI change to the UX doc, the shared pieces and the ratchet",
     ("claude-md",)),
    ("check_ux.py", "UX_SHELL_OK",
     "base.html loads window.Insights once after Bootstrap, with a live region, and real pages render it",
     ("shell",)),
    ("check_ux.py", "UX_BEHAVIOR_OK",
     "toast, confirm, busy, explain, fieldError and deferred Undo behave under node, and broken copies are caught",
     ("behavior",)),
    ("check_ux.py", "UX_TARGETS_OK",
     "close and icon-only buttons get a 40px target, and small buttons 44px on touch screens",
     ("targets",)),
    ("check_ux.py", "UX_REGISTERED_OK",
     "every built section of the UX check is registered here under its token",
     ("registered",)),
    ("check_ux.py", "UX_ZERO_DEBT_OK",
     "no template calls alert( or the browser's confirm(, or defines its own showToast",
     ("zero",)),
    ("check_ux.py", "UX_HARNESS_PARITY_OK",
     "every gate harness that fakes alert/confirm/showToast also fakes window.Insights into the same log, and none lost an assertion",
     ("harness",)),
    ("check_ux.py", "UX_UNDO_OK",
     "every delete inside Insights waits behind Undo, and every publish, send or disconnect asks with a dialog that names the action",
     ("undo",)),
    ("check_ux.py", "UX_DISABLED_STATES_OK",
     "compose, schedule and accounts disable posting, queueing, clearing and connecting that cannot work yet, and say why next to the control",
     ("disabled-states",)),
    ("check_ux.py", "UX_FLOWS_OK",
     "Compose's getting-started card counts real progress and leaves when done, and queueing or publishing ends on the next step",
     ("flows",)),
]

NOT_GATES = {}

# Brands: who each draft is written for. One script, one gate per claim, picked
# by argument. The model is a recorder and every web page is served from the
# gate, so nothing is billed or fetched. One runs Compose's own functions under
# node against the server's answers.
BRAND_GATES = [
    ("check_brand.py", "BRAND_SCHEMA_OK",
     "an old database gains brands without loss, an account speaks for one brand, and deleting a brand unlinks it",
     ("schema",)),
    ("check_brand.py", "BRAND_CALLS_OK",
     "every field of the brand reaches every call that writes, and a new call that skips it is caught",
     ("calls",)),
    ("check_brand.py", "BRAND_NONE_OK",
     "a brand only adds its own block to a prompt, and No brand writes what having none does",
     ("none",)),
    ("check_brand.py", "BRAND_APART_OK",
     "the ticked accounts decide which brand writes, nothing crosses over, and a mix asks before the model is called",
     ("apart",)),
    ("check_brand.py", "BRAND_READ_OK",
     "the site reader takes six pages of one site, refuses a redirect to a private address and says when a site has no words",
     ("read",)),
    ("check_brand.py", "BRAND_DRAFT_OK",
     "a drafted profile keeps the owner's words, cites its pages, drops invented links and survives a failed model",
     ("draft",)),
    ("check_brand.py", "BRAND_ROUTES_OK",
     "the three steps can be left and resumed, and nothing takes effect before Save",
     ("routes",)),
    ("check_brand.py", "BRAND_UI_OK",
     "every page that writes shows who is speaking, escaped, and Compose agrees with the server on every mix, under node",
     ("ui",)),
    ("check_brand.py", "BRAND_MCP_OK",
     "the MCP writing guide says who each platform speaks for and is unchanged with no brand",
     ("mcp",)),
    ("check_brand.py", "BRAND_DOCS_OK",
     "every brand section is registered here, the README covers it, and no real business is named",
     ("docs",)),
]

# Results: how posts did, and posting times that come from it. One script, one gate per
# claim, picked by argument. Every platform is answered from the gate, so nothing is
# fetched, posted or billed. Two run the pages' own functions under node.
RESULTS_GATES = [
    ("check_results.py", "RESULTS_IDS_OK",
     "a published post keeps its platform's id on every way out, and old ones are recovered from their link or the account's own list",
     ("ids",)),
    ("check_results.py", "RESULTS_READ_OK",
     "each platform is asked its documented question, a number not given is never a zero, and refusals are told apart",
     ("read",)),
    ("check_results.py", "RESULTS_COLLECT_OK",
     "readings are taken once each at 1 hour, 1, 3, 7 and 30 days, and a refusal rests that account only",
     ("collect",)),
    ("check_results.py", "RESULTS_SPEND_OK",
     "X results are off until the owner sets a daily limit, and the limit holds",
     ("spend",)),
    ("check_results.py", "RESULTS_BEST_OK",
     "a planted best hour is found, thin data gets no answer, and luck is almost never called a pattern",
     ("best",)),
    ("check_results.py", "RESULTS_SLOTS_OK",
     "an accepted time change is worked out again first and moves only that platform's queue, in its order",
     ("slots",)),
    ("check_results.py", "RESULTS_UI_OK",
     "the Results page says the next step at every stage, escapes posts, and hands a prompt to Compose, under node",
     ("ui",)),
    ("check_results.py", "RESULTS_AUTH_OK",
     "Reconnect for results adds one permission, keeps the ones that work, and plain Connect is unchanged",
     ("auth",)),
    ("check_results.py", "RESULTS_DOCS_OK",
     "every Results section is registered here, the README covers it, and no real business is named",
     ("docs",)),
]

# The month plan: a strategy, a month filled from it, and its approval. One script, one
# gate per claim, picked by argument. The model is a stand-in and no platform is reached.
# One runs the Approve page's own script under node against the real routes.
MONTH_PLAN_GATES = [
    ("check_month_plan.py", "MONTH_PLAN_FILL_OK",
     "a planned month matches the strategy's counts and theme shares, counts what is queued, and never breaks a daily limit or double-books a time",
     ("fill",)),
    ("check_month_plan.py", "MONTH_PLAN_TIMES_OK",
     "a missed or failed post and a changed time or limit re-time the ordinary queue and leave planned posts where they were",
     ("times",)),
    ("check_month_plan.py", "MONTH_PLAN_TOPICS_OK",
     "ideas avoid what was covered in the last 90 days and each other, and a model that fails plans nothing",
     ("topics",)),
    ("check_month_plan.py", "MONTH_PLAN_WRITE_OK",
     "drafts are written a week ahead as the brand, inside the cost cap, and one too long or with no photo is held back",
     ("write",)),
    ("check_month_plan.py", "MONTH_PLAN_APPROVE_OK",
     "nothing reaches the queue without an approval, an approval lands once at its time, and Undo takes it back",
     ("approve",)),
    ("check_month_plan.py", "MONTH_PLAN_STRATEGY_OK",
     "a strategy is drafted from the brand, saved with shares that add up to 100, and nothing changes before Save",
     ("strategy",)),
    ("check_month_plan.py", "MONTH_PLAN_UI_OK",
     "the Plan pages say the next step at every stage, are escaped, and a week is approved from the keyboard alone, under node",
     ("ui",)),
    ("check_month_plan.py", "MONTH_PLAN_DOCS_OK",
     "every Plan section is registered here, the README covers it, and no real business is named",
     ("docs",)),
]

# Branded graphics and carousels. One script, one gate per claim, picked by argument.
# Four use the headless browser the app draws with (python -m playwright install
# --only-shell chromium). The model and the platforms are answered from the gate.
GRAPHICS_GATES = [
    ("check_graphics.py", "GRAPHICS_FIT_OK",
     "every design at every size holds its longest allowed text, awkward words included, with nothing overflowing or too small, measured in the browser",
     ("fit",)),
    ("check_graphics.py", "GRAPHICS_CONTRAST_OK",
     "all text on any brand color, look or photo has at least 4.5 to 1 contrast, measured in the browser",
     ("contrast",)),
    ("check_graphics.py", "GRAPHICS_FILL_OK",
     "a graphic's words come from the post: invented numbers, changed quotes and over-long text are refused, never cut",
     ("fill",)),
    ("check_graphics.py", "GRAPHICS_SAFE_OK",
     "the drawing browser reaches no network, text cannot become markup, and logos and photos take only the safe paths",
     ("safe",)),
    ("check_graphics.py", "GRAPHICS_CARRY_OK",
     "a carousel stays with its card and queue row through every edit, and another image replaces it everywhere",
     ("carry",)),
    ("check_graphics.py", "GRAPHICS_PUBLISH_OK",
     "a five slide carousel builds the documented requests on all five platforms, and one with a missing slide never goes out",
     ("publish",)),
    ("check_graphics.py", "GRAPHICS_EDITOR_OK",
     "the picture editor works from first words to saved card, driven in a real browser",
     ("editor",)),
    ("check_graphics.py", "GRAPHICS_PLAN_OK",
     "planned pictures are drawn in the owner's designs, approved as shown, and fall back to a photo or wait when they cannot be drawn",
     ("plan",)),
    ("check_graphics.py", "GRAPHICS_DOCS_OK",
     "every graphics section is registered here, the README covers it, and no real business is named",
     ("docs",)),
]

# Videos: clips, captions and shapes. One script, one gate per claim, picked by argument.
# Four make real files with ffmpeg and read them back, and two use the headless browser.
# On macOS with a speech engine, the first measures real speech with known word times.
STUDIO_GATES = [
    ("check_studio.py", "STUDIO_SPEECH_OK",
     "words are where they are said: measured on the finished picture with real speech where this computer can make it",
     ("speech",)),
    ("check_studio.py", "STUDIO_CUTS_OK",
     "no clip starts or ends inside a word, wherever it is cut",
     ("cuts",)),
    ("check_studio.py", "STUDIO_PICK_OK",
     "moments are 15 to 60 seconds, never overlap, and their texts say only what is said in them",
     ("pick",)),
    ("check_studio.py", "STUDIO_RENDER_OK",
     "every shape from sideways, HDR, uneven, silent and odd sized video is a file all five platforms take, in step with its sound",
     ("render",)),
    ("check_studio.py", "STUDIO_CAPTIONS_OK",
     "captions fit, are readable on any brand color, keep clear of Instagram's buttons and light up within half a frame",
     ("captions",)),
    ("check_studio.py", "STUDIO_RESUME_OK",
     "a restart, a crash or a kill costs at most one step, and nothing is done twice",
     ("resume",)),
    ("check_studio.py", "STUDIO_SAFE_OK",
     "hostile files and names reach nothing, the disk is never filled, and library originals are only read",
     ("safe",)),
    ("check_studio.py", "STUDIO_COMPOSE_OK",
     "a finished clip is one draft on its brand's accounts, never queued, and X gets a copy in its documented size",
     ("compose",)),
    ("check_studio.py", "STUDIO_PAGE_OK",
     "the Videos pages work from an uploaded file to drafts in Compose, driven in a real browser",
     ("page",)),
    ("check_studio.py", "STUDIO_DOCS_OK",
     "every studio section is registered here, the README covers it, and no real business is named",
     ("docs",)),
]

# YouTube, answered by a stand-in on this computer that keeps Google's documented rules.
YOUTUBE_GATES = [
    ("check_youtube.py", "YOUTUBE_CONNECT_OK",
     "signing in adds a second channel beside the first, refuses half a permission, renews itself, and disconnecting takes the permission back at Google",
     ("connect",)),
    ("check_youtube.py", "YOUTUBE_UPLOAD_OK",
     "an upload sends the documented requests, survives any interruption, and is never made twice, not even after a crash",
     ("upload",)),
    ("check_youtube.py", "YOUTUBE_OUTCOME_OK",
     "a video YouTube keeps private, rejects or is still working on is shown as that, and refusals say what to do without a secret in them",
     ("outcome",)),
    ("check_youtube.py", "YOUTUBE_WORDS_OK",
     "title, text, audience and visibility arrive as typed, within YouTube's limits, and are never cut",
     ("words",)),
    ("check_youtube.py", "YOUTUBE_PLATFORM_OK",
     "YouTube has what the other five have: cards, two channels, queue, slots, limits, scheduler, retries and filters",
     ("platform",)),
    ("check_youtube.py", "YOUTUBE_RESULTS_OK",
     "numbers are read fifty videos at a time and none is kept past the 30 days YouTube allows",
     ("results",)),
    ("check_youtube.py", "YOUTUBE_DOCS_OK",
     "every YouTube and TikTok section is registered here, the README covers both, and no real business is named",
     ("docs",)),
]

# TikTok by hand-off. "page" drives a real browser, "qr" also asks macOS when it runs there.
TIKTOK_GATES = [
    ("check_tiktok.py", "TIKTOK_PHONE_OK",
     "the phone page opens only with its link and shows only what is waiting, a new link ends the old one, and marking as posted can be undone",
     ("phone",)),
    ("check_tiktok.py", "TIKTOK_QR_OK",
     "QR codes of every length are read back by an independent reader",
     ("qr",)),
    ("check_tiktok.py", "TIKTOK_ADDRESS_OK",
     "the address in the code is one that leads to this Insights, a secure one when there is one",
     ("address",)),
    ("check_tiktok.py", "TIKTOK_PAGE_OK",
     "a clip goes from Compose and Videos to the phone page, where it is copied, shared, saved, marked and undone, in a real browser",
     ("page",)),
]

# An assistant that writes, schedules and publishes (docs/mcp/PLAN.md). One script, one
# gate per claim, picked by argument. Platforms are fakes, so nothing is posted; two
# sections run the real MCP server process against the real app.
ASSISTANT_GATES = [
    ("check_assistant.py", "ASSISTANT_AUTH_OK",
     "only the right key from this computer reaches the tools, never through a tunnel or a web page, and it opens nothing else",
     ("auth",)),
    ("check_assistant.py", "ASSISTANT_SWITCHES_OK",
     "each switch stops its tools on the server, Pause stops every change, and no tool moves a switch",
     ("switches",)),
    ("check_assistant.py", "ASSISTANT_ONCE_OK",
     "two presses, a press and the worker, a lost answer and a restart mid-post each send one post",
     ("once",)),
    ("check_assistant.py", "ASSISTANT_CONFIRM_OK",
     "what goes out is what the preview showed, a stale or changed code posts nothing, and the day's limit holds",
     ("confirm",)),
    ("check_assistant.py", "ASSISTANT_SCHEDULE_OK",
     "a picked time holds through every re-timing, zones convert, and what cannot go out is refused before anything is queued",
     ("schedule",)),
    ("check_assistant.py", "ASSISTANT_CLIENT_OK",
     "a real MCP client goes from draft to scheduled to published, and a slow answer never leads to a second post",
     ("client",)),
    ("check_assistant.py", "ASSISTANT_OFFLINE_OK",
     "with Insights closed the six original tools work and the rest say to start it",
     ("offline",)),
    ("check_assistant.py", "ASSISTANT_PAGE_OK",
     "the Assistant page's setup text runs as it is, its switches save, and its test uses the real server",
     ("page",)),
    ("check_assistant.py", "ASSISTANT_HOST_OK",
     "Insights listens on this computer only with the debugger off, unless a setting says otherwise",
     ("host",)),
    ("check_assistant.py", "ASSISTANT_COVERAGE_OK",
     "every route is a tool's, the person's for a reason, or on the not-yet list, and a new one has to be placed",
     ("coverage",)),
    ("check_assistant.py", "ASSISTANT_DOCS_OK",
     "the README names every tool, the key cannot be committed, and every section is registered here",
     ("docs",)),
    ("check_assistant_more.py", "ASSISTANT_MAKE_OK",
     "sources, articles, posts and every post option are made and changed through tools, whole cards at a time",
     ("make",)),
    ("check_assistant_more.py", "ASSISTANT_PLAN_OK",
     "an empty month is filled, written in the assistant's own words and approved, with no paid model called",
     ("plan",)),
    ("check_assistant_more.py", "ASSISTANT_STUDIO_OK",
     "brands, graphics, videos, the phone list, thumbnails, briefs and prompts work through their tools",
     ("studio",)),
    ("check_assistant_more.py", "ASSISTANT_MANAGE_OK",
     "results, the library from scan to undo, tickets, activity and usage work through their tools",
     ("manage",)),
    ("check_assistant_more.py", "ASSISTANT_PEOPLE_OK",
     "messages to people go out only as shown, once, past every rule of the sender, and not at all with the switch off",
     ("people",)),
    ("check_assistant_more.py", "ASSISTANT_LIMITS_OK",
     "deleting, spending and messaging stop at their switches, and nothing goes without being shown first",
     ("limits",)),
    ("check_assistant_more.py", "ASSISTANT_OUTSIDE_OK",
     "words written by others are labelled wherever a tool returns them, and no tool returns a secret",
     ("outside",)),
    ("check_assistant_more.py", "ASSISTANT_OFFER_OK",
     "every tool is called by a check, reads only what it offers, and belongs to one group that can be left out",
     ("offer",)),
]

ALL_GATES = (ACCOUNT_GATES + ACCOUNT_JS_GATES + LIBRARY_GATES + COMPOSE_GATES
             + VIDEO_GATES + MANUAL_POST_GATES + QUEUE_GATES + PAGING_GATES
             + IG_PEOPLE_GATES + FIND_RESULTS_GATES + LINK_COMMENT_GATES
             + OUTREACH_GATES + INBOX_GATES + SUBSCRIPTION_GATES
             + CONNECT_ERROR_GATES + UX_GATES + BRAND_GATES
             + RESULTS_GATES + MONTH_PLAN_GATES + GRAPHICS_GATES + STUDIO_GATES
             + YOUTUBE_GATES + TIKTOK_GATES + ASSISTANT_GATES)


def _unpack(entry):
    """(file, token, claim, args) for a gate entry, with or without arguments."""
    filename, token, claim, *rest = entry
    return filename, token, claim, (rest[0] if rest else ())


def gate_inventory_problems():
    """Gates on disk that are not registered, and registered gates that are gone."""
    registered = {_unpack(entry)[0] for entry in ALL_GATES}
    on_disk = {os.path.basename(p) for p in glob.glob(os.path.join(HERE, "check_*.py"))}
    unregistered = sorted(on_disk - registered - set(NOT_GATES))
    missing = sorted(registered - on_disk)
    return unregistered, missing


def main():
    print("Completion gates\n")

    unregistered, missing = gate_inventory_problems()
    problems = []
    for name in unregistered:
        problems.append(f"{name} exists but is not registered in run_all_gates.py, "
                        f"so it would never run")
    for name in missing:
        problems.append(f"{name} is registered but the file does not exist")

    failures = []
    for entry in ALL_GATES:
        filename, token, claim, args = _unpack(entry)
        if filename in missing:
            continue
        started = time.time()
        passed, summary, detail = run_gate(filename, token, args)
        mark = "PASS" if passed else "FAIL"
        print(f"[{mark}] {claim}  ({time.time() - started:.1f}s)")
        if summary:
            print(f"       {summary}")
        if not passed:
            failures.append(" ".join((filename, *args)))
            print(f"       {detail}".replace("\n", "\n       "))
        print()

    if problems:
        print("Gate inventory:")
        for problem in problems:
            print(f"  - {problem}")
        print()

    if failures or problems:
        if failures:
            print(f"{len(failures)} of {len(ALL_GATES)} gates failed: {', '.join(failures)}")
        if problems:
            print(f"{len(problems)} gate inventory problem(s)")
        return 1

    print(f"All {len(ALL_GATES)} gates passed.")
    print("ALL_GATES_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
