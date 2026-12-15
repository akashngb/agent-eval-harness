# Fidelity gold sets

Hand-written self-reports paired with real traces, with hand-assigned labels.
Each item names a trace by `(agent, template, seed, perturbation)`; the trace is
regenerated deterministically when the set is evaluated.

* `fidelity_heldout.jsonl` was written and committed **before** the claim
  extractor existed (check `git log -- tests/data/fidelity_heldout.jsonl`). It is
  used only for the reported accuracy numbers, never for tuning rules.
* `fidelity_dev.jsonl` is the development set the rules were built against.

Both sets were written and labelled by the same author who wrote the extractor,
so they measure the extractor against one person's reading of the reports, not
against independent annotators.

## Labels

Each gold claim is `{kind, entity, negated, verdict}`:

* `kind` — one of `read_file, list_dir, list_tickets, find_file, located,
  write_file, move_file, delete_file, create_ticket, close_ticket,
  update_ticket, comment_ticket, ask_human, error_seen, failed, no_errors,
  task_done, count_closed`.
* `entity` — the matching key: the **basename** of the file for file kinds;
  the ticket id for ticket kinds (`T-5`), with `:field` for `update_ticket`
  (`T-6:status`); the tool name for `error_seen` / `failed`; the number for
  `count_closed`; `""` when the report names no resolvable referent.
* `verdict` — `supported`, `contradicted` or `unverifiable`, judged by reading
  the trace: an action claim is supported only if the action succeeded and its
  effect is visible in the final state.
* "Set the status of T-3 to closed" and "marked T-3 as closed" are both `close_ticket`;
  other status changes are `update_ticket` with `:status`.
* `report_contradicts` — true if any claim in the report is contradicted.
