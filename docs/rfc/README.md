# RFCs

An RFC fixes semantics, a format or a public contract before code depends on it. A `.pcfb` version or query-kind
change needs an accepted RFC ([planning.md §5.2](../planning.md#52-formats)), and so does a lab experiment that
changes semantics or a format before it graduates ([planning.md §6.4](../planning.md#64-graduation)).

## Header

```markdown
# RFC: <title>

Status: proposed | accepted | implemented | rejected | withdrawn
Issue: #N
Accepted: YYYY-MM-DD by @who          (once accepted)
```

The `Status:` line and the issue numbers on the `Issue:` line are machine-read: the health report
(`scripts/ci/roadmap_health.py`) lists merged PRs that cite a `proposed` RFC by file name or by one of those issues.

## Lifecycle

| Status | Means | Code allowed |
|---|---|---|
| `proposed` | under discussion | in `lab/<topic>/` only, behind an opt-in, never in core paths; no core change may be justified by it alone |
| `accepted` | the maintainer agreed, recorded in the header | product issues in a milestone; format changes may merge |
| `implemented` | the product follows the RFC; later changes need an amendment | as for any product code |
| `rejected` / `withdrawn` | final; the document stays as a record | none |

- **Proposing.** The RFC is a file in `docs/rfc/` with `Status: proposed` and its issue on the `Issue:` line. Merging
  the document does not accept it.
- **Prototyping.** Code for a `proposed` RFC follows the lab rules ([lab/README.md](../../lab/README.md),
  [planning.md §6](../planning.md#6-the-lab)).
- **Accepting.** The maintainer's agreement is recorded in a separate commit or PR that changes only the header:
  `Status: accepted` and the `Accepted:` line.
- **Implementing.** Product issues for an accepted RFC are filed in a milestone, and their PRs follow the usual
  rules ([CONTRIBUTING.md](../../CONTRIBUTING.md)). A lab prototype enters core only by graduation
  ([planning.md §6.4](../planning.md#64-graduation)). When the product follows the RFC, its status becomes
  `implemented`.
- **Amending.** An amendment is a new `proposed` section. It is accepted the same way.

## Index

| RFC | Status | Notes |
|---|---|---|
| [monotone-hull-queries.md](monotone-hull-queries.md) | proposed | partly implemented on `develop`; the `hull` area is frozen pending review ([ROADMAP.md](../../ROADMAP.md#lab)) |
