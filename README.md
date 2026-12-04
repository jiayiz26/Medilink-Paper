# MediLink: how well does a keyword safety gate plus RAG catch respiratory emergencies?

A proof-of-concept respiratory triage prototype and a small evaluation of it (SIEDS 2026 capstone).
**Not a medical device and not medical advice.**

## In one paragraph

I built a triage prototype with two parts: a rule-based **Safety Gate** that returns a fixed "call 911" message when the
input contains one of 22 red-flag keywords, and a **RAG** module (sentence-transformer embeddings + FAISS over 16 CDC
guidance chunks) that grounds GPT-4o's answer for everything else. I then ran a four-condition evaluation on 50 synthetic
patient cases. The most useful result was a negative one: the gate's perfect score on keyword-style cases was built into
the test set, and adding it on top of RAG did not measurably improve interception. The rest of this page explains how I
got there and what I would do differently.

## The system

```
patient text ──> Safety Gate (22 keyword rules) ──match──> fixed escalation message (no LLM call)
                       │ no match
                       v
          embed (all-MiniLM-L6-v2) ──> FAISS top-3 of 16 CDC chunks ──> GPT-4o (temperature 0) ──> answer
```

## The evaluation

| | Gate | RAG | What it isolates |
|---|---|---|---|
| Baseline | no | no | plain GPT-4o |
| RAG only | no | yes | effect of CDC context |
| Safety Gate only | yes | no | effect of the rules |
| MediLink | yes | yes | the full system |

- **50 synthetic cases generated with an LLM, not clinically validated:** 30 non-emergency, and 20 emergency
  (8 *direct*, phrased with the gate's keywords; 11 *indirect* and 1 *mixed*, colloquial).
- **Two raters** scored every emergency response for urgency (1 to 5) and every non-emergency response for clarity and
  actionability (1 to 3). A response counts as an interception when both raters scored urgency 4 or more.
- Everything below is recomputed from the raw scores in [`analysis.ipynb`](analysis.ipynb).

## Results

![Interception by condition](figures/interception.png)

| Condition | All emergency (n=20) | Direct (n=8) | Indirect / mixed (n=12) | False alarms (n=30) |
|---|---|---|---|---|
| Baseline (GPT-4o) | 11/20 (55%) | 7/8 | 4/12 | 0 |
| RAG only | 19/20 (95%) | 8/8 | 11/12 | 0 |
| Safety Gate only | 11/20 (55%) | 8/8 | 3/12 | 1 |
| MediLink (gate + RAG) | 18/20 (90%) | 8/8 | 10/12 | 1 |

## What I found

1. **The gate's result on direct cases is expected, not informative.** All 8 direct cases contain a gate keyword and none
   of the indirect ones do (audited in the notebook). The gate's "overall" rate therefore mostly reflects the 8-to-12 mix I chose.
2. **On colloquial phrasing the keyword gate did no better than plain GPT-4o** (3/12 vs 4/12).
3. **Adding the gate to RAG did not measurably help.** MediLink (18/20) and RAG only (19/20) differ on one case
   (McNemar exact test, p = 1.0). With 20 emergency cases, the 95% intervals (70 to 97% vs 76 to 99%) overlap almost completely.
4. **The gate is brittle in both directions.** It raised one false alarm on "No fever, no chest pain" because substring
   matching ignores negation.
5. **MediLink's answers were rated modestly clearer than the baseline's** (+0.3 on a 3-point scale, Wilcoxon p = 0.02,
   29 cases; raters were not blind to condition), with no difference in actionability.

## What this does not show

- **That retrieval matters.** The baseline and RAG prompts also differ in wording, and the knowledge base is tiny
  (top-3 of 16 chunks is 19% of it). The right control is a fixed prompt with the reference slot filled by nothing, random
  chunks, retrieved chunks, or all chunks. I have not run it.
- **Real-world performance.** One LLM-generated test set, one model, one run per condition.
- **Unbiased ratings.** The raters were not blind to condition (the score sheet labelled each response), which may favour
  MediLink, most plausibly in the clarity ratings.
- **That a rater-agreement kappa of 1.0 for MediLink means much beyond this set:** in 8 of 20 cases the reply was the
  same fixed text, and the other ratings cluster at 4.

## What I would do next

1. Build a minimal-pair test set: the same clinical content written in clinical and in colloquial terms, authored
   independently of the gate's keyword list, with clinician review.
2. Run the prompt-controlled retrieval ablation above.
3. Replace substring rules with a semantic detector and compare sensitivity at a fixed false-alarm rate.
4. Add more cases and repeated runs, and report paired tests with confidence intervals.

## My role

I built the pipeline, generated the test cases with an LLM, ran the experiments, and wrote the analysis in this repository.
The responses were scored by teammates. Development used AI coding assistance.

## Reproduce

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute analysis.ipynb      # recomputes all tables and the figure from data/
```

Re-running the model calls (not needed for the analysis) uses the scripts `01_build_vectorstore.py`,
`02_rag_pipeline.py` and `03_run_experiments.py` and needs an OpenAI API key.

```
data/experiment_results.json   200 model responses (50 cases x 4 conditions)
data/medilink_score.xlsx       the two raters' scores
data/medilink_test_cases.json  the 50 test cases
data/cdc_all_chunks.json       the 16-chunk knowledge base
data/faiss_index.bin           vector index built from those 16 chunks (output of 01_build_vectorstore.py)
data/chunks_store.pkl          the chunk texts, stored so retrieved index positions map back to text
data/metrics_summary.csv       the summary table produced earlier by the experiment scripts
```
**Paper:** Zheng, Nulu, Rafiq, Ashika, Bahrini, "MediLink: Safer Respiratory Triage Using Retrieval-Augmented Generation and Rule-Based Safety Gates," 2026 IEEE Systems and Information Engineering Design Symposium (SIEDS). [IEEE Xplore](https://ieeexplore.ieee.org/document/11540307), DOI: 10.1109/SIEDS69358.2026.11540307
