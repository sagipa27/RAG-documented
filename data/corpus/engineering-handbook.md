# Engineering Handbook

## Code Review

Every pull request requires at least one approving review from a code owner.
Changes touching payment processing or authentication require two approvals, one
of which must come from the Security guild.

Reviews should be completed within one business day. A PR open for more than five
business days without review is escalated to the team lead automatically.

## Deployment

Deployments to production run through the release pipeline only; manual
deployment is disabled. The pipeline requires a green build, passing integration
tests, and an approved change record for anything touching tier-1 services.

Deployment windows are Monday through Thursday, 09:00 to 16:00 local time.
Friday deploys require director approval. There is a full freeze from 15 December
to 2 January.

## Incident Management

Severity levels:

- **P1** — customer-facing outage or data loss. Page on-call immediately,
  incident channel opened within 5 minutes, executive update every 30 minutes.
- **P2** — major degradation with a workaround. Response within 30 minutes
  during business hours.
- **P3** — minor issue, no customer impact. Handled in the next sprint.

Every P1 and P2 requires a written postmortem within 5 business days. Postmortems
are blameless and are reviewed in the weekly reliability meeting.

## On-Call

On-call rotations are one week, Monday to Monday. Engineers are compensated with
a flat weekly stipend plus time off in lieu for any page outside business hours.
No engineer may be on call for more than two consecutive weeks.

## Testing Standards

New services require unit test coverage above 70% before production release.
Integration tests are mandatory for any endpoint that writes to a database.
Flaky tests are quarantined, not deleted, and must be fixed within two sprints.
