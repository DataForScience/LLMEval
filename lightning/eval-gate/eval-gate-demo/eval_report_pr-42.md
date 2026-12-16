## Eval gate: fail

| | Accuracy |
|---|---|
| main, mean of 10 runs | 96.0% |
| this pull request | 61.7% |
| change | -34.3 points |
| gate limit | 93.1% |

- Accuracy fell 34.3 points. The tolerance is 2.9 points.
- Accuracy 61.7% is below the 80% floor.

<details><summary>20 tickets that main gets right and this run missed</summary>

| Ticket | Expected | Got |
|---|---|---|
| Do you offer a nonprofit discount? We are a registered 501(c)(3). | billing | none |
| I need a W-9 for our accounts payable team before they can pay your invoice. | billing | none |
| Dashboard charts show yesterday's data even after I hit refresh. | bug | none |
| Webhook deliveries started failing with a 500 error at 3 PM today. | bug | none |
| Please remove a former employee, j.ortiz@acme.com, from our workspace. | account_access | none |
| Our SSO login through Okta fails with an invalid SAML response error. | account_access | none |
| I need to transfer workspace ownership to my colleague before I leave the company. | account_access | none |
| My account is locked after too many login attempts. How long does the lock last? | account_access | none |
| How do I change the email address I use to sign in? | account_access | none |
| A teammate accepted the invite but still sees an access denied page. | account_access | none |
| I want to merge my two accounts into one. | account_access | none |
| Under GDPR, I request a copy of all personal data you hold about me. | data_privacy | none |
| Please delete my account and all associated data permanently. | data_privacy | none |
| Where are your servers located? We need EU data residency. | data_privacy | none |
| Do you have a signed DPA we can review before purchase? | data_privacy | none |
| We need to know your data retention period for deleted projects. | data_privacy | none |
| Is customer data used to train any machine learning models? | data_privacy | none |
| Our legal team needs your SOC 2 Type II report. | data_privacy | none |
| How quickly do you notify customers after a data breach? | data_privacy | none |
| Please confirm that backups are purged within 30 days of deletion. | data_privacy | none |

</details>
