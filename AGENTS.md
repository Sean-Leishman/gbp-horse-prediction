# Project memory

<!-- vault:shared:begin -- generated from `99 Templates/Project AGENTS.md`; edits here are overwritten by `vault-project sync` -->
## Project memory

This repo's working memory lives at the repo root, **symlinked from the second-brain vault**
(canonical copy in `~/Projects/Nordorn/07 Projects/<name>/`). Edit through the symlink —
never fork a copy into the repo. A forked copy is invisible to the vault, and the wiki
cannot reason about what it cannot see. The repo gitignores these paths for that reason.

- `Notes.md`     — current truth: overview, architecture, subsystem map.
- `LOG.md`       — append-only session log, newest first.
- `Todo.md`      — the build order. Keep it honest each session.
- `PLAN.md`      — active plan for in-flight work (absent when nothing's in flight).
- `DECISIONS.md` — load-bearing decisions; each carries the constraint it implies.

## The vault is reachable from this repo

`.vault/` is a symlink to the second-brain vault root (gitignored — local only). Every vault
path in this file resolves through it, so read them directly rather than guessing:

- `.vault/04 Indexes/Working with Claude.md` — how the vault operates. **Read this before
  writing anything into the vault.**
- `.vault/CLAUDE.md` — the vault's binding contract (raw layers are read-only; Base Notes are
  proposed, never silently created).
- `.vault/00 Vault Guide.md` — folder purposes, capture pipeline, note types.
- `.vault/08 Trackers/Current WIP.md` — the board. What the user is actually meant to do next.
- `.vault/04 Indexes/Wiki Index.md` — catalog of what the wiki already knows. Check here
  before concluding something is a new idea.
- `.vault/05 Base Notes/` — synthesised knowledge. Link to a Base Note rather than restating it.

The vault's rules bind you when you write into it: don't touch `01 Fleeting Notes/`,
`02 Sources/` or `06 Daily Notes/` (raw, read-only), and *propose* Base Notes rather than
creating them silently.

## Session start — read before acting

1. Read `Notes.md`, the top 2–3 `LOG.md` entries, and `PLAN.md` if present.
2. Skim `DECISIONS.md` — the **Constraint** lines are the do/don't rules not to violate.
   A root file may be an index over branches (`notes/`, `decisions/`, `log/`, `plans/`): open a
   branch only for the area you're touching, at the exact `.vault/...` path its index line gives.
3. The latest entry's **State of play** line in `LOG.md` (or its `## Open / next` in older entries) is the starting point.
4. Check for divergence before building on top: unpushed commits, un-pulled remote changes,
   uncommitted files from a prior session.
5. Before calling work done, run this repo's `## How to verify` commands (below the shared
   region). If the section is missing, write it with the user first.

Tickets, RFCs, Jira comments (draft, then post only on the user's approval) and hand-off size
(one plan per hand-off): *Tickets, RFCs and hand-offs* in `.vault/04 Indexes/Working with Claude.md`.

Don't re-derive what's already written. If `PLAN.md` and the ask disagree, confirm first.

**Optional: Vikunja tasks.** If the `vikunja` MCP tools are loaded, this project may also have a
Vikunja project of the same name at https://tasks.home.internal (ideas and next tasks; the trial
is to see whether it beats `Current WIP.md` for project work). Where one exists, you may list its
open tasks at session start, file ideas that come up mid-session as tasks there, and at session
end mark finished tasks done with a comment naming the commit. It doesn't replace `Todo.md`,
`LOG.md` or the board step below. If there's no such project, don't create one unasked.

## Session end / before auto-compact — write before stopping

1. Prepend or refresh a dated `LOG.md` entry, written for a reader who wasn't there. It opens with
   one **State of play · Next · Learned** line, so you can pick the work up again from that line
   alone, then What changed / Decisions / Learnings / Open-next. Do this *before* compaction, not only at session end.
   Past 5 entries, run `.vault/scripts/vault-project roll-log <name>`.
   If `PLAN.md` was re-planned (goal, approach, steps or scope — not ticks), archive the new
   version and add a semantic entry to `plans/HISTORY.md` (format: *Plan revisions* in
   `.vault/04 Indexes/Working with Claude.md`).
2. Update `Notes.md` if state or architecture changed (propose the diff; the user owns it),
   and check off / add to `Todo.md`.
3. A load-bearing decision → `### D-NNN` in `DECISIONS.md`, with its **Referent** and
   **Constraint** lines. Supersede, never delete.
4. A lesson from a fixed bug or a wrong belief → hold it in the cheapest form that stops a
   repeat: a test or lint rule whose failure says what to fix, else a **Constraint** in
   `DECISIONS.md`, and a `LOG.md` note only for what neither can carry (measurements, rejected
   approaches). If the same problem comes back despite a note, the note failed: move the lesson
   up to a test or a Constraint.
5. The agent itself got something wrong here (wrong command, wrong assumption, wrong file) → add
   one line to this repo's `AGENTS.md` below the shared region, or a small tool that line describes.
6. A learning useful on a *different* project → say so and offer to promote it to the vault.
   Project work that traps generalisable knowledge in the project folder is a leak.
7. If this session changed the project's *status* — a kill, a falsification, a shipped premise —
   update `08 Trackers/Current WIP.md` in the vault in the same pass. The log is history;
   the board is the instruction. A finding that doesn't reach the board doesn't exist.
8. Commit (one line, no `Co-Authored-By` trailer) and push if a remote exists.

These memory files are not code — touching them never requires touching the codebase.
Full convention: `04 Indexes/Working with Claude.md` in the vault.

## This region is generated — don't edit it here

Everything between the `vault:shared` markers is rendered from `99 Templates/Project AGENTS.md`
in the vault and is overwritten by `scripts/vault-project sync`. To change what *every* project
tells its agent, edit the template. Project-specific instructions go **below the closing
marker**, where they survive syncs.

`AGENTS.md` is the canonical file. `CLAUDE.md` is a symlink to it so Claude Code, Codex,
Cursor, Gemini CLI and friends all read the same instructions.
<!-- vault:shared:end -->

This repo's working memory lives at the repo root, **symlinked from the second-brain vault**
(canonical copy in `07 Projects/gbp-horse-prediction/`). Edit through the symlink — don't fork a copy.

- `Notes.md`     — current truth: overview, state, blockers.
- `LOG.md`       — append-only session log, newest first.
- `PLAN.md`      — active plan for in-flight work.

## Session start — read before acting

1. Read `Notes.md`, the top 2–3 `LOG.md` entries, and `PLAN.md` if present.
2. The latest open items in `LOG.md`/`Notes.md` are the starting point.

Don't re-derive what's already written. If `PLAN.md` and the ask disagree, confirm first.

## Session end / before auto-compact — write before stopping

1. Prepend or refresh a dated `LOG.md` entry (What changed / Decisions / Learnings / Open-next),
   written for a reader who wasn't there. Do this *before* compaction, not only at session end.
2. Update `Notes.md` if state changed.
3. A learning useful on a *different* project → flag for promotion to the vault.

These memory files are not code — touching them never requires touching the codebase.
Full convention: `Working with Claude.md` in the vault's `04 Indexes/`.

## How to verify

Run from the repo root with the project venv. None of these reads a holdout year.

- `.venv/bin/python -m py_compile *.py` — every script still parses.
- `.venv/bin/python test_pipeline.py` — synthetic races through features, split and a few steps of each model; prints `OK` (~5s). Writes only to a temp dir.
- `bash -n run_holdout_when_ready.sh` — the cron trigger still parses.
- After a feature change only: `.venv/bin/python leak_check.py` (~3 min, D-004).

Never part of verifying:

- `holdout.py` / `holdout_2017.py` — one-shot, pre-registered; only cron runs them (D-015).
- `data_import.py` while a holdout scrape is unfinished — it pulls a partial year into `6-model-data.csv`.
