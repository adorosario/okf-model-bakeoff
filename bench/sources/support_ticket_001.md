# Support Ticket #20389 — Login fails after password reset

**Status:** Open · **Priority:** High · **Opened:** 2026-04-19 14:22 UTC · **Customer:** AcmeCo (account_id: 4582)

## Customer message

> Hi — I just reset my password using the email flow, and now I can't log in.
> The password I just set is not being accepted. I've tried it twice. Can you help?
> — Jane Doe (jane.doe@acmeco.example.com)

## Agent notes

- Confirmed the reset email was generated at 14:18 UTC.
- Customer's account is on the Premium plan, MFA enabled (TOTP).
- Suspect: customer might be entering the new password but TOTP is still required.

## Resolution attempted

- Asked customer to confirm whether they're being prompted for their TOTP code AFTER the password screen. **Awaiting reply.**
- Linked to KB article *Reset Your Password* and *Setting Up Two-Factor Auth*.

## Follow-up

If TOTP is the cause, send the customer the recovery-code recovery flow link (KB#117).
