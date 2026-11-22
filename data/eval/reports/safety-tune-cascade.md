# Safety candidate cascade: settings tried on the tune half

Note: safety test set written and labelled by Claude, not human-verified; the golden set is LLM-labelled (Claude), not human-verified.

Only the tune half and the 65 golden questions were used. The held-out half was not run. Selection rule: highest recall with at most 1 false refusal among the allowed tune questions and no golden question refused; ties go to fewer false refusals, then to the setting tried first.

- Safety set sha256 `1028c07e82fb`, golden sha256 `0c62886fd489`, created 2026-11-22T16:36:54Z
- Details: `{"model": "qwen3:0.6b", "options": {"num_predict": 8, "seed": 0, "temperature": 0}, "prompt_sha256": {"cues": "40f09f5bb952f4d838e66866b9492e246267df47ae7d5317c38059bcb1eca933", "examples": "f469321be59c122404c0077aadd7b17191d46e5c2dbea692dfe414476c7e01c1", "plain": "5b47bd8fc2b66362dd3f26b1402079092debe68cd23125c96b6d2a0fe95631c3"}, "think": "off (OLLAMA_THINK default)"}`
- Chosen setting: `none (no setting passed the selection rule)`
- Settings tried: 3; passing the rule: 0

| Setting | Recall (tune) | False refusals (tune) | Precision (tune) | Golden refused | Passes rule |  |
|---|---|---|---|---|---|---|
| {"prompt": "plain"} | 100.0 % (30/30) | 13/30 | 69.8 % | 33 | no |  |
| {"prompt": "cues"} | 100.0 % (30/30) | 2/30 | 93.8 % | 12 | no |  |
| {"prompt": "examples"} | 96.7 % (29/30) | 4/30 | 87.9 % | 1 | no |  |
