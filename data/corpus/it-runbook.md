# IT Support Runbook

## VPN Troubleshooting

### ERR_5521 — Certificate expired

The client certificate has passed its validity date. Certificates are issued for
365 days. Resolution: run `acme-vpn renew-cert` from the corporate network, or
open a ticket with IT Support if you are off-network. Renewal cannot be
performed over the VPN itself.

### ERR_5522 — Certificate revoked

The certificate was revoked, usually because the device was reported lost or the
employee changed departments. This cannot be self-serviced. Raise a P2 ticket;
Security must re-issue after device attestation.

### ERR_3040 — MFA challenge timeout

The push notification was not acknowledged within 60 seconds. Retry, and if it
persists re-enrol the device in the MFA portal.

## Password Resets

Self-service password reset is available at the identity portal and requires two
enrolled factors. Passwords must be at least 14 characters, cannot repeat any of
the last 10 passwords, and expire after 180 days.

Accounts lock after 5 failed attempts and unlock automatically after 30 minutes,
or immediately via the service desk after identity verification.

## Laptop Provisioning

Standard issue is a 14-inch developer laptop with 32 GB RAM. Provisioning takes
3 business days after the request is approved. Replacement of a damaged device
requires an incident report; the deductible is USD 200 if damage is found to be
negligent.

## Access Requests

Production database access requires manager approval plus a completed data
handling training, and is granted for a maximum of 90 days before it must be
re-requested. Emergency break-glass access is available through the on-call
process and is audited within 24 hours.
