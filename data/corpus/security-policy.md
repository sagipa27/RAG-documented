# Information Security Policy

## Data Classification

Four levels apply to all company information:

- **Public** — approved for external release.
- **Internal** — default for business data; not for external sharing.
- **Confidential** — customer data, financials, contracts. Encrypted at rest and
  in transit; access on a need-to-know basis.
- **Restricted** — credentials, encryption keys, regulated personal data.
  Access requires named approval and is logged.

Confidential and Restricted data may not be copied to personal devices, personal
cloud storage, or third-party AI tools that are not on the approved vendor list.

## Encryption Standards

Data at rest uses AES-256. Data in transit uses TLS 1.3; TLS 1.2 is permitted
only for legacy integrations with a documented exception expiring within 12
months. Encryption keys rotate every 90 days and are stored in the managed key
vault, never in source code or configuration files.

## Incident Reporting

Suspected security incidents must be reported to the Security team within one
hour of discovery, regardless of time of day. Do not attempt to investigate a
suspected compromise on your own — preserve the system state and escalate.

Confirmed breaches involving personal data trigger regulatory notification
obligations within 72 hours, coordinated by Legal.

## Vendor Review

Any third-party service that will process Internal data or above requires a
security review before contract signature. The review covers SOC 2 status, data
residency, subprocessor list, and breach notification terms. Reviews take
approximately 15 business days.

## Acceptable Use

Company devices may be used for incidental personal purposes. Prohibited on all
company systems: circumventing security controls, installing unapproved remote
access software, and sharing account credentials with anyone, including
colleagues and managers.
