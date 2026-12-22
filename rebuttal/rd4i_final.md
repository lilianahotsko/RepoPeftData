We thank the reviewer for the detailed review and especially for checking the released code. Both implementation observations are correct, and we address them first.

**BPTT.** The released trainer detaches the GRU state after every training commit, so the effective BPTT window is one commit, not 16 as stated. We will correct Section 3.4 and Appendix E.

**Static on the evolution track.** The evaluator regenerates Code2LoRA-Static's adapter from each commit's own snapshot embedding, so Code2LoRA-Static is not stale on the evolution track. We will change the staleness explanation in Section 6.2 and Discussion Q2. The gap between Code2LoRA-Evo and Code2LoRA-Static therefore reflects Evo's training on commit-derived tasks together with its recurrence. As the reviewer notes, the submission does not separate the two, and the revision will say so.

**Seed variation.** On the evolution track, over three training runs per hypernetwork (test EM, mean ± std):

| Method | CR | IR |
|---|---|---|
| Code2LoRA-Static | 55.5 ± 0.1 | 60.7 ± 0.1 |
| Code2LoRA-Evo | 59.9 ± 0.5 | 64.3 ± 0.3 |

The gap (+4.4 CR, +3.6 IR) holds in every run: the weakest Code2LoRA-Evo run (59.4 CR) is above the strongest Code2LoRA-Static run (55.7 CR). The revision will report these means and standard deviations in Table 3 and add run-to-run variation for the remaining configurations.

**Matched data.** We agree that a snapshot-trained model on the same commit-derived tasks is the right comparison for isolating recurrence. Until the matched comparison is in place, the revision will present the evolution-track gain as a system-level result.

**Matched context limits.** The different limits affect very few examples. Static-track training prefixes average 352 tokens (median 216). Only 1.39% exceed the 2,048-token limit of FFT and Single LoRA, and 0.09% exceed Code2LoRA's 8,192. All methods truncate from the left, so for that 1.4% only the earliest lines of the test file are lost. Even so, the revision will rerun all fine-tuned baselines under one re-verified configuration with matched context limits, and report the comparisons with Code2LoRA-Static from those runs.

**Repository dependence.** We agree with both points:
- "The pretrained model fails" does not prove the prefix is insufficient. The revision will rename the split to "solved / not solved by the backbone without context" and drop the term "repository-knowledge-required". The split still separates the methods (Table 12): on instances the backbone does not solve, RAG and dependency-resolved context recover about 10% (10.1 / 9.7 and 9.6 / 9.5), while Code2LoRA-Static recovers 38.1 / 41.5.
- This shows that parametric adaptation helps where context injection does not. The revision adds the constant and shuffled conditioning controls the reviewer suggests and reports their outcome.

We thank the reviewer again; the careful check of the code improved the paper substantially.
