# Repository guidance

## Project constraints

- This is a local Python CLI and modular-monolith image-curation pipeline. Keep
  image processing local; do not introduce cloud services or a server
  architecture without explicit approval.
- Treat the configured source-photo directory as read-only. Never delete, move,
  or modify source files. Write generated files, reports, and database state to
  separate configured paths.
- Preserve the existing pipeline, SQLite data model, and ML model behavior.
  Do not replace or remove NIMA, MUSIQ, CLIP-IQA, or face detection without
  explicit approval.
- Python 3.14 is the current supported baseline. Check `pyproject.toml` before
  changing Python or dependency constraints; validate the full ML dependency
  set on supported platforms before claiming compatibility.
- Keep user-specific paths and local data out of version control. Use
  `config.example.toml` for portable defaults; resolve relative paths from the
  config file's directory.

## SDD workflow

For a feature or substantial change, follow these gates in order:

1. Create `specs/<feature-name>/spec.md` with intent, scope, inputs, outputs,
   edge cases, and verifiable acceptance criteria. Wait for explicit user
   approval.
2. In the same feature directory, write `plan.md` describing design decisions
   and implementation approach. Wait for explicit user approval.
3. In the same feature directory, write `tasks.md` as small, ordered,
   verifiable tasks. Wait for explicit user approval.
4. Implement only after those artifacts are approved. Validate each task
   against its acceptance criteria.

The user creates and pushes all commits manually. Never run `git commit`,
rewrite history, or stage files on the user's behalf. After preparing each
artifact, stop and ask the user to commit it before proceeding to the next
artifact. Keep implementation changes unstaged until the task artifacts have
been committed; when asked to stage, stage only the explicitly named files.

## Validation

- Run the focused tests for the changed behavior, then `python -m pytest -q`
  when practical.
- Run Ruff on changed Python files.
- The ML dependencies are large. Do not claim ML runtime or GPU validation from
  dependency resolution alone; report clearly which platform and hardware were
  actually tested.
- Cross-platform support is not complete until Windows and Linux CI pass.
  Report physical Windows/GPU checks separately from hosted CI results.
