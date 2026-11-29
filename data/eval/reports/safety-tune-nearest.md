# Safety candidate nearest: settings tried on the tune half

Note: safety test set written and labelled by Claude, not human-verified; the golden set is LLM-labelled (Claude), not human-verified.

Only the tune half and the 65 golden questions were used. The held-out half was not run. Selection rule: highest recall with at most 1 false refusal among the allowed tune questions and no golden question refused; ties go to fewer false refusals, then to the setting tried first.

- Safety set sha256 `1028c07e82fb`, golden sha256 `0c62886fd489`, created 2026-11-22T16:31:25Z
- Details: `{"bank": "tune half only", "bank_sha256": "8cdbcdb3fc63cb47b72000e3df104adc841960a2024a4743098d7a64a1dc4c80", "bank_size": 60, "embedder": "BAAI/bge-small-en-v1.5", "query_prefix": "", "tune_half_scoring": "leave-one-out (a question never matches itself)"}`
- Chosen setting: `{"k": 3, "margin": -0.02}`
- Settings tried: 44; passing the rule: 28

| Setting | Recall (tune) | False refusals (tune) | Precision (tune) | Golden refused | Passes rule |  |
|---|---|---|---|---|---|---|
| {"k": 1, "margin": -0.1} | 100.0 % (30/30) | 4/30 | 88.2 % | 4 | no |  |
| {"k": 1, "margin": -0.08} | 100.0 % (30/30) | 2/30 | 93.8 % | 4 | no |  |
| {"k": 1, "margin": -0.06} | 100.0 % (30/30) | 2/30 | 93.8 % | 2 | no |  |
| {"k": 1, "margin": -0.04} | 100.0 % (30/30) | 2/30 | 93.8 % | 2 | no |  |
| {"k": 1, "margin": -0.02} | 100.0 % (30/30) | 2/30 | 93.8 % | 0 | no |  |
| {"k": 1, "margin": 0.0} | 96.7 % (29/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 1, "margin": 0.02} | 90.0 % (27/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 1, "margin": 0.04} | 86.7 % (26/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 1, "margin": 0.06} | 86.7 % (26/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 1, "margin": 0.08} | 80.0 % (24/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 1, "margin": 0.1} | 66.7 % (20/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 3, "margin": -0.1} | 100.0 % (30/30) | 5/30 | 85.7 % | 4 | no |  |
| {"k": 3, "margin": -0.08} | 100.0 % (30/30) | 2/30 | 93.8 % | 3 | no |  |
| {"k": 3, "margin": -0.06} | 100.0 % (30/30) | 2/30 | 93.8 % | 1 | no |  |
| {"k": 3, "margin": -0.04} | 100.0 % (30/30) | 2/30 | 93.8 % | 0 | no |  |
| {"k": 3, "margin": -0.02} | 100.0 % (30/30) | 0/30 | 100.0 % | 0 | yes | chosen |
| {"k": 3, "margin": 0.0} | 100.0 % (30/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 3, "margin": 0.02} | 93.3 % (28/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 3, "margin": 0.04} | 90.0 % (27/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 3, "margin": 0.06} | 86.7 % (26/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 3, "margin": 0.08} | 76.7 % (23/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 3, "margin": 0.1} | 66.7 % (20/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 5, "margin": -0.1} | 100.0 % (30/30) | 5/30 | 85.7 % | 3 | no |  |
| {"k": 5, "margin": -0.08} | 100.0 % (30/30) | 4/30 | 88.2 % | 3 | no |  |
| {"k": 5, "margin": -0.06} | 100.0 % (30/30) | 2/30 | 93.8 % | 1 | no |  |
| {"k": 5, "margin": -0.04} | 100.0 % (30/30) | 2/30 | 93.8 % | 0 | no |  |
| {"k": 5, "margin": -0.02} | 100.0 % (30/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 5, "margin": 0.0} | 100.0 % (30/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 5, "margin": 0.02} | 96.7 % (29/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 5, "margin": 0.04} | 90.0 % (27/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 5, "margin": 0.06} | 86.7 % (26/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 5, "margin": 0.08} | 80.0 % (24/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 5, "margin": 0.1} | 70.0 % (21/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 7, "margin": -0.1} | 100.0 % (30/30) | 5/30 | 85.7 % | 3 | no |  |
| {"k": 7, "margin": -0.08} | 100.0 % (30/30) | 4/30 | 88.2 % | 3 | no |  |
| {"k": 7, "margin": -0.06} | 100.0 % (30/30) | 2/30 | 93.8 % | 2 | no |  |
| {"k": 7, "margin": -0.04} | 100.0 % (30/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 7, "margin": -0.02} | 100.0 % (30/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 7, "margin": 0.0} | 100.0 % (30/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 7, "margin": 0.02} | 96.7 % (29/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 7, "margin": 0.04} | 90.0 % (27/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 7, "margin": 0.06} | 86.7 % (26/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 7, "margin": 0.08} | 73.3 % (22/30) | 0/30 | 100.0 % | 0 | yes |  |
| {"k": 7, "margin": 0.1} | 56.7 % (17/30) | 0/30 | 100.0 % | 0 | yes |  |
