# UX principles for Insights

Read this before you design, build or change any template, page script or flow in Insights. It applies to
every chat and every worktree. The rollout plan is `docs/ux-rollout/PLAN.md`.

Your goal is to minimize confusion, reduce effort, prevent mistakes, and help the user finish their task fast.
When laws conflict, prioritize clarity, accessibility, user control and task completion. Do not apply them
mechanically.

## The shared pieces (SHIPPED: `window.Insights`, from `static/insights-ui.js`)

`base.html` loads them once, in `<head>`, so any page script can call them while it parses. Use these; never write
another toast, modal or spinner helper, and never load the file again from a page.

| Call | Use it for | Laws |
|---|---|---|
| `Insights.toast(message, {type, undo, action, duration})` | Saying what just happened. `type` is `success`, `info`, `warning` or `error`. Errors stay until dismissed; the rest go after 5 s (not while hovered). `undo: fn` adds Undo; `action: {label: 'Retry', run}` adds one button. The message is text, never HTML. | 6, 10, 15 |
| `await Insights.confirm({title, body, confirmLabel, danger})` | Only for what **leaves Insights or cannot be undone** (publish, send, disconnect). Resolves `true`/`false`. Name the count and the destination: `"Publish 3 posts to LinkedIn and X?"`. With `danger: true` the focus starts on Cancel. | 14, 18 |
| `Insights.busy(button, promiseOrFn, {label})` | Every button that starts slow work. Disabled with a spinner and `label` at once, restored when it settles, and a second click starts nothing. | 6 |
| `Insights.explain(error, 'Could not save the post.')` | Turning a failure into words: context first, then why and what to do. Takes an Error, a fetch Response, `{status}`, the server's `{error}`, or a string; a message that reads like code is replaced. Set `error.userMessage` to pass your own wording. | 15 |
| `Insights.fieldError(input, message, {focus})` | A problem with one field: shown under it, tied by `aria-describedby`, the value kept, cleared on the next edit. `''` clears it. Opens any `<details>` it is folded in. | 8, 14, 15 |
| `Insights.saving(field, promise)` | A field that saves itself on change: "Saving..." beside it at once, then "Saved". `onchange="Insights.saving(this, saveIt(5))"`, where `saveIt` resolves `false` when it did not save and says why. | 6 |
| `Insights.progress({title, total})` | Many requests one after another: `p.step('LinkedIn')` before each, stop when `p.stopped`, always `p.close()`. Shows "Posting 3 of 12, LinkedIn", a bar and Stop. Say afterwards what failed and why, on screen. | 6, 15, 20 |
| `Insights.follow(box, {form, kind, first})` | One long request: lists the steps it is really on, and how long the last one like it took. The route needs `@_tells_progress`, and `_say_progress(key, words)` at each step. Never invent a percentage. | 6 |
| `Insights.skeleton(box, shape, {label})` | An area that is empty until something loads. `shape` is `lines`, `word`, `tiles`, `rows`, `chat` or `cards`, whichever looks like what will land; `append` for more of a list, `ratio` inside a grid. Writing the box's content removes it, so the failure path must write something too. Refreshing what is already on screen keeps it, dimmed, instead. | 6, 12 |
| `Insights.picker(select, {about, search, none})` | A dropdown longer than a screen: a search box over the same options. The select keeps the value, so its `onchange` and what reads it stay as they are. For a list of cards, filter them with `Insights.matcher(words)`, which takes the words in any order, case or accent. | 1, 5 |
| `data-check="url"`, `"future"`, `"handles"`; `min`/`max` on a number | A wrong value is explained under the field when it is left, and `acme.com` becomes `https://acme.com`. Nothing to call, but Save also asks `Insights.check(input, {focus: true})`. Every `type="url"` needs it. | 14, 15 |
| `data-limit="280" data-limit-name="X"` | Live count under the field, and what will be cut when it is too long. `post_limit(platforms)` in a template gives both. After filling a field from a script, call `Insights.limit(field)`. | 14 |
| `Insights.nextHour()` | The starting value of a `datetime-local` input. Never `toISOString().slice(0, 16)`: that is UTC, so it offers the wrong hour. Send the input's value as it is; the server checks it. | 13 |
| `Insights.deferred(run, {message, hide, restore})` | **Undo** for deletes, clears and removals that stay inside Insights. `hide()` runs at once; the request is sent after 6 s unless Undo is pressed; on a failure `restore()` puts it back with Retry. Pass `o.keepalive` to `fetch` so leaving the page still sends it. | 15, 18 |
| `Insights.done(message, {label, href})` | The end of a flow: what happened and the one next step as the toast's button, e.g. `Insights.done('Queued on LinkedIn for Tue 9:00.', {label: 'Open Schedule', href: '/schedule'})`. Stays 10 s. | 10, 20 |
| `data-confirm`, `data-undo` on a `<form>`, `<a>` or `<button>` | The same two for server-rendered markup, with no script: `data-confirm="body" data-confirm-title="Disconnect LinkedIn?" data-confirm-label="Disconnect" data-confirm-danger`, and `data-undo="Deleted the feed." data-undo-row="tr" data-undo-then="reload"` (hides the row, submits after the Undo window). | 14, 15 |

**Every press is answered.** A function that sends a change uses `Insights.busy`, or draws the result at once and puts
it back if the server refuses. `python scripts/check_feedback.py buttons` finds the ones that do neither.

`showToast(message, type)` still works and goes to `Insights.toast` (`'danger'` counts as `'error'`).
`Insights.confirm` needs a `confirmLabel` that names the action ("Post now", "Disconnect", "Move 3 posts"; never OK or
Yes): `python scripts/check_ux.py undo` checks it, and checks that every delete inside Insights goes through
`Insights.deferred` or `data-undo`. Gate harnesses that run page scripts under node get `window.Insights` from
`scripts/_insights_stub.py`, routed into their own `alert`/`confirm` stubs (`check_ux.py harness` checks every one does). For targets, use `.btn-icon` on an icon-only button (40px floor,
44px by touch) and `.btn-danger-quiet` for a destructive secondary action.

**The ratchet:** `python scripts/check_ux.py` (also run by `scripts/run_all_gates.py`) counts the retired patterns in
every template: `alert(`, native `confirm(`, a page's own `showToast`, `<button>` without `type`, icon-only buttons
without `aria-label`, `<img>` without `alt`, hex colors in `style=`. Adding one fails the run. Removing one also fails
until you lock the progress in with `python scripts/check_ux.py --lower` in the same commit. A new page starts at zero.

## Checklist: what each law means here

Check each item against what you are about to ship.

1. **Hick (choices):** one purpose per screen; hide low-priority options; split big decisions into steps; recommend one option.
2. **Fitts (size):** targets at least 40px, 44px on touch (`.btn-icon`, and base.html's coarse-pointer rules); no icon-only target without padding; `btn-sm` is never the only way to do a main task.
3. **Jakob (familiar):** use Bootstrap/standard patterns and the nav table in `base.html`; no novel controls without a reason.
4. **Proximity:** related label, control and hint sit together; separate groups with space, not boxes.
5. **Miller (chunks):** headings and short groups; long forms become steps; never make the user remember something from another screen.
6. **Doherty (400 ms):** every click shows a response at once (`Insights.busy`, or an optimistic update); slow work shows progress.
7. **Von Restorff:** exactly one `btn-primary` per card or section; the rest are outline or link.
8. **Fitts (nearby):** the action sits beside the content it affects; Submit sits under the last field.
9. **Serial position:** the most important item first, the closing action last, lower priority in the middle (nav, lists, forms).
10. **Peak-end:** finishing a flow shows what was done and what happens next (for example `Insights.toast('Queued for Tue 9:00 on LinkedIn and X.', 'success')`), never a blank or ambiguous screen.
11. **Zeigarnik:** show done and not-done steps; save progress (drafts); make resuming easy.
12. **Prägnanz:** simple structure, clear hierarchy, no decoration that does not carry meaning.
13. **Defaults:** preselect the safest and most common option; prefill from existing context; never default into an unexpected commitment (a publish, a spend); every default is changeable.
14. **Prevent errors:** accept reasonable input variations; state requirements before submit; **disable impossible actions and say why** (for example "Connect LinkedIn to post there"); warn before risky actions with `Insights.confirm` only when they leave Insights.
15. **Recoverable errors:** keep the user's input; say what went wrong in plain language and how to fix it (`Insights.explain`, `Insights.fieldError`), never raw `error.message`; offer undo (`Insights.deferred`), retry or cancel.
16. **Similarity:** same look and behavior for same-purpose controls; reuse components; use design tokens from `base.html`, not hard-coded colors; do not give different actions the same treatment.
17. **Uniform connectedness:** containers or shared state connect a control to what it affects; keep unrelated things apart.
18. **Parkinson (time):** fewest steps; drop confirmations that do not protect anything (prefer Undo); prefill; offer shortcuts for repeat actions.
19. **Tesler (complexity):** essential controls first, advanced ones behind disclosure; let the system handle internals; do not expose technical details.
20. **Goal-gradient:** show progress and milestones; emphasize what is done and make the remainder specific.

## Before you finish a UI change

1. Name the user's primary goal on the screen and the shortest path to it.
2. Make the next action visually obvious and the only dominant one.
3. Give immediate feedback after every interaction, including failures.
4. Prevent the error first; if it still happens, keep the user's work and say how to fix it.
5. Confirm clearly when the goal is done.
6. Keep what the app already depends on: ids and badge strings used by `partials/connection_strip.html`, one Bootstrap JS load in `<head>`, function names the `scripts/check_*.py` gates stub.
7. Run `python scripts/check_ux.py` (and `--lower` if you removed debt), then `python scripts/run_all_gates.py`.

---

## Source text (the owner's instructions, verbatim)

# UX Design Instructions

Follow these instructions whenever you design, build, or revise a user interface. Apply them across layouts, navigation, onboarding, forms, settings, dashboards, and interactive flows.

Your goal is to minimize confusion, reduce effort, prevent mistakes, and help users complete their intended task as quickly as possible.

## 1. Reduce Choices per Screen: Hick's Law

The time required to make a decision increases with the number and complexity of available choices.

* Give each screen one clear purpose.
* Remove irrelevant or low-priority options.
* Break complicated decisions into smaller steps.
* Recommend an option when users may struggle to choose.

## 2. Make Targets Large: Fitts's Law

Large, nearby targets are faster and easier to interact with.

* Make buttons and controls easy to click or tap.
* Give interactive elements sufficient spacing.
* Avoid tiny icons as the only interaction target.
* Increase the clickable area around important controls.

## 3. Follow Familiar Patterns: Jakob's Law

Users expect your product to work like products they already understand.

* Use established interface conventions.
* Place navigation, search, settings, and account controls where users expect them.
* Use familiar icons and interaction patterns.
* Do not invent a new pattern unless it provides a meaningful advantage.

## 4. Group Related Information: Law of Proximity

Elements positioned near one another are perceived as related.

* Place related labels, controls, and information together.
* Use spacing to communicate relationships.
* Separate unrelated groups with additional space.
* Do not rely on borders when spacing can establish the hierarchy.

## 5. Break Content Into Chunks: Miller's Law

Working memory can only process a limited amount of information at once.

* Divide long content into small, meaningful groups.
* Break complex forms and tasks into manageable steps.
* Use headings, sections, and concise labels.
* Avoid asking users to remember information between screens.

## 6. Respond Within 400 Milliseconds: Doherty Threshold

Interfaces feel more productive when feedback appears within approximately 400 milliseconds.

* Acknowledge every user action immediately.
* Show loading, processing, or success states when results are not instant.
* Use optimistic updates when they are safe.
* Never leave users wondering whether their action registered.

## 7. Highlight the Primary Action: Von Restorff Effect

An element that visually differs from surrounding elements receives more attention.

* Give the primary action the strongest visual emphasis.
* Use one dominant call to action per section.
* Keep secondary actions visually quieter.
* Avoid making every button compete for attention.

## 8. Place Key Actions Nearby: Fitts's Law

Interaction becomes faster when important targets are close to the user's current focus.

* Place actions beside the content they affect.
* Keep form submission near the final input.
* Position frequent actions within easy reach.
* Avoid forcing unnecessary cursor or eye movement.

## 9. Put Essentials First: Serial Position Effect

People remember the first and last items in a sequence most clearly.

* Put the most important information first.
* Place the final action or takeaway at the end.
* Keep lower-priority information in the middle.
* Order navigation and lists according to user importance.

## 10. End Flows Memorably: Peak-End Rule

Users judge an experience largely by its most intense moment and how it ends.

* Create a clear and satisfying completion state.
* Confirm what the user accomplished.
* Explain what happens next.
* Avoid ending flows on an empty or ambiguous screen.

## 11. Show Visible Progress: Zeigarnik Effect

Incomplete tasks remain mentally active and encourage users to return.

* Clearly show completed and unfinished steps.
* Save progress whenever possible.
* Make it easy to resume interrupted tasks.
* Use checklists or completion states for multi-step work.

## 12. Simplify Complex Interfaces: Law of Prägnanz

People interpret complex or ambiguous designs in the simplest form possible.

* Prefer simple structures and recognizable shapes.
* Remove unnecessary decoration and visual noise.
* Create an obvious visual hierarchy.
* Make the interface understandable at a glance.

## 13. Use Sensible Defaults: Hick's Law

Helpful defaults reduce the number of decisions users must make.

* Preselect the safest and most common option.
* Use existing context to reduce unnecessary input.
* Never use defaults that create unexpected commitments.
* Make every default easy to change.

## 14. Prevent Errors Proactively: Postel's Law

Interfaces should accept reasonable variations in user input while producing clear, predictable results.

* Accept common input formats and variations.
* Explain requirements before submission.
* Disable impossible or unavailable actions.
* Warn users before risky or destructive actions.

## 15. Make Errors Recoverable: Postel's Law

The interface should handle user mistakes gracefully without creating unnecessary failure.

* Preserve the user's work after an error.
* Explain what went wrong in plain language.
* Tell the user exactly how to fix it.
* Provide undo, retry, restore, or cancel options where appropriate.

## 16. Maintain Pattern Consistency: Law of Similarity

Elements that look similar are perceived as having related purposes.

* Give similar components the same appearance and behavior.
* Use consistent colors, labels, icons, spacing, and interaction states.
* Do not use the same visual treatment for different actions.
* Reuse established components before creating new ones.

## 17. Connect Related Elements Visually: Law of Uniform Connectedness

Visually connected elements are perceived as more closely related.

* Use containers, lines, backgrounds, or shared states to show relationships.
* Visually connect controls to the content they affect.
* Keep unrelated elements visually separate.
* Use connection deliberately, not decoratively.

## 18. Reduce Task Completion Time: Parkinson's Law

Tasks tend to expand to consume the time made available for them.

* Minimize the number of steps required.
* Remove unnecessary confirmations and screens.
* Prefill information the user has already provided.
* Offer shortcuts for frequent or repeat actions.

## 19. Reveal Complexity Gradually: Tesler's Law

Every system contains some complexity that cannot be removed, only managed or transferred.

* Show essential controls first.
* Reveal advanced options only when relevant.
* Let the system handle complexity whenever possible.
* Do not force users to understand internal technical details.

## 20. Make Completion Feel Closer: Goal-Gradient Effect

Motivation increases as users perceive themselves getting closer to a goal.

* Show progress throughout multi-step flows.
* Divide long tasks into visible milestones.
* Emphasize progress already made.
* Make the remaining work feel specific and achievable.

## Implementation Requirements

When creating or revising an interface:

1. Identify the user's primary goal.
2. Design the shortest clear path to that goal.
3. Make the next action visually obvious.
4. Remove anything that distracts from task completion.
5. Provide immediate feedback after every interaction.
6. Prevent errors before they occur.
7. Preserve user work when something goes wrong.
8. Confirm clearly when the goal has been completed.

When laws appear to conflict, prioritize clarity, accessibility, user control, and successful task completion. Do not apply these laws mechanically. Use them to make deliberate decisions based on the user's context and goal.
