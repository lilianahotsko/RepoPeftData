---
title: "Code2LoRA: Y Combinator Winter 2027 Application Packet"
subtitle: "Request for Startups: AI for the Air-Gapped Economy"
author: "Liliana Hotsko, founder"
date: "November 2026"
---

# How to use this packet

This document contains everything for the Winter 2027 application: positioning, a fact sheet, a ready-to-paste answer for every field, scripts for both videos, interview preparation and a pre-submission checklist.

Anything in **[brackets]** is a fact only the founder can confirm. Do not submit a bracket as a guess. Every number outside brackets comes from the paper, the website or PyPI. Keep them identical everywhere: application, video, website and interview.

## The style these answers follow

Accepted YC applications tend to read the same way, and every answer below was written to match:

1. **The first sentence answers the question.** A partner spends a few minutes per application. If they only read the first line of each answer, they should still understand the company.
2. **Plain words over category words.** "Banks can't paste their code into ChatGPT" instead of "enterprise-grade privacy-preserving AI."
3. **Numbers instead of adjectives.** "63.8% vs. 47.6%" instead of "significantly better."
4. **Honest about what isn't done.** Saying "no revenue, Python only, 1.5B model" reads as founder clarity, not weakness. Overclaiming is the fastest way to lose a reviewer.
5. **One non-obvious insight.** The application has to show something the founder understands that outsiders don't. Here it is: *inside an air gap, GPUs and approved models are fixed, but the code changes every day.*

\newpage

# Positioning

## Company description (50 characters or fewer)

Primary:

> **On-prem coding AI that knows your codebase** (42 characters)

Alternatives:

- `Air-gapped coding AI that knows your code` (41)
- `Private coding AI that learns your codebase` (43)

## One sentence

> Code2LoRA makes self-hosted coding models know your codebase, so teams that can't send code to an AI API still get an assistant that understands their software.

## Thirty seconds

> Banks, defense contractors and medical-device companies use AI to write code, but their most sensitive code can't go to Copilot or Claude. For that code they run open-weight models on their own servers, and those models know nothing about it. Code2LoRA compiles a repository into a small adapter for the model in milliseconds, keeps it current with every commit, and never leaves the building. On 604 real repositories it beats retrieval by 16 points without adding a single token to the prompt.

## The insight

> Inside an air-gapped network three things are fixed: the GPUs, because procurement takes months; the approved model, because every new model needs a security review; and the people, because there are few ML engineers. The only thing that changes daily is the code. Retrieval spends the fixed GPUs on re-sending code. Fine-tuning creates new models to re-approve. Code2LoRA keeps the approved model and swaps a small file per repository.

## Why this fits the request for startups

The request asks for "on-prem models, deployment tooling, security accreditation, and hardware." Code2LoRA is the first two. It is an on-prem model capability, open-weight models that know your code, delivered as deployment tooling: CPU adapter generation, CI updates and an offline install.

\newpage

# Fact sheet

Use only these numbers. Each one is on the website or in the paper.

**Research**

- Paper: arXiv 2606.06492. Benchmark: 604 real Python repositories, with held-out repositories the model never saw.
- Task: test-assertion completion, exact match. Base model: Qwen2.5-Coder-1.5B.
- Unseen repositories: **63.8%** for Code2LoRA, 47.6% for retrieval (RAG), 51.4% for full fine-tuning and 54.1% for fine-tuning plus retrieval (the strongest baseline).
- Known repositories: **66.2%** for Code2LoRA vs. 64.0% for a LoRA trained separately for each repository.
- Repositories created after the training cutoff: **74.1%** with the Live engine, the best of all methods.
- Adapter generation: **under 10 ms** in one forward pass. Storage: **8 KB per repository**, compared with 37 MB for a per-repository LoRA.
- Extra prompt tokens per request: **0**. Retrieval adds 1,536 or more.

**Product**

- CLI: `pip install code2lora`, MIT license, shipped June 24, 2026. It runs on a laptop CPU through GGUF and llama.cpp, needs 8 GB of RAM, and has an offline mode (`C2L_OFFLINE=1`).
- Open checkpoints on Hugging Face (`code2lora`), a browser demo on Hugging Face Spaces, and the website at code2lora.app.
- Two engines. **Snapshot** builds one adapter from one state of the code. **Live** is a GRU over commit diffs that updates the adapter incrementally on each commit.

**Market evidence**

- 50–60 engineers and engineering leaders interviewed, September–October 2026.
- 14 came back asking how to integrate it into their own workflow.
- PyPI: 69 downloads in the last month. Don't headline this number; it includes mirrors and bots.
- [N design-partner pilots scheduled or running]
- [N letters of intent]

**Timeline**

- January 22, 2026: first commit (research).
- June 2026: paper submitted; CLI released on PyPI.
- September 2026: customer discovery begins [in incubator name].
- October 2026: commercial website launched.

\newpage

# Application answers (ready to paste)

## Founders

**Who writes code, or does other technical work on your product? Was any of it done by a non-founder? Please explain.**

> I do. I designed and trained the hypernetwork, built the 604-repository benchmark, ran every experiment on H100 GPUs, wrote the paper (arXiv 2606.06492), and shipped the CLI (`pip install code2lora`), the open checkpoints, the browser demo and the website. No non-founder has written product code. My supervisors at the University of Waterloo, Professors Pengyu Nie and Yuntian Deng, guided the research direction and co-authored the paper, and will stay on as technical advisors with equity. Co-author Yinxi Li [contributed ___ to the research; no product code].

**Are you looking for a cofounder?**

> Yes: someone who has sold software into defense, banking or healthcare and been through their security reviews and procurement. I can build the technology. The hard part of this market is earning trust inside those walls, and I want a partner who has done it before.

## Founder video

See the founder video section. Keep it to 60 seconds and under 100 MB, with nothing but you talking.

## Company

**Company name:** Code2LoRA

**Describe what your company does in 50 characters or less.**

> On-prem coding AI that knows your codebase

**Company URL:** https://code2lora.app/

**Demo:** upload the video from the demo video shot list below (under 3 minutes and 100 MB).

**Please provide a link to the product.**

> https://huggingface.co/spaces/code2lora/code2lora-gru-demo

**Login credentials:** leave empty. None are needed.

**What is your company going to make? Please describe your product and what it does or will do.**

> Code2LoRA makes self-hosted coding models know your codebase, so teams that can't send code to an AI API still get an assistant that understands their software.
>
> Banks, defense contractors and medical-device makers use AI coding tools, but their most sensitive code can't be sent to Copilot or Claude. For that code they run open-weight models like Qwen on their own servers, and those models know nothing about it. The two usual fixes break inside an air gap. Retrieval pastes thousands of tokens of code into every prompt, burning GPUs that took months to procure. Fine-tuning per repository needs an ML team, goes stale in days, and produces a new model that security has to approve again.
>
> We trained a hypernetwork that reads a repository and writes a small LoRA adapter for the model in one forward pass, in under 10 ms. The repository's knowledge lives in the weights instead of the prompt. Our Live engine updates the adapter with every commit, so it never goes stale and nobody retrains anything. Everything runs inside the customer's network: adapters are generated on CPU and served on their GPUs or a laptop, fully offline. Each adapter is a small file per repository that can be audited, kept separate per project, and deleted.
>
> On a 604-repository benchmark, Code2LoRA gets 63.8% exact match on repositories it has never seen, against 47.6% for retrieval and 54.1% for the strongest fine-tuning baseline. It matches a LoRA trained separately for each repository (66.2% vs. 64.0%) with no training.
>
> Today it's a free CLI for Python and Qwen2.5-Coder. Next is the enterprise version: an offline installer, CI integration that rebuilds adapters on every merge, and the documentation security teams need to approve it. Then more languages and larger models, in the order our design partners need them.

**Where do you live now, and where would the company be based after YC?**

> Waterloo, Canada / San Francisco, USA [confirm]

**Explain your decision regarding location.**

> The largest buyers of air-gapped AI are US defense contractors, banks and healthcare companies, and the investors and AI engineers who understand this market are concentrated in San Francisco. I'll keep close ties to Waterloo, where the research started, for hiring ML engineers and continuing the research. [Add your visa situation if relevant.]

## Progress

**How far along are you?**

> The research is published, and the product works on real code. The paper is on arXiv, and the checkpoints and the 604-repository benchmark are public on Hugging Face. `pip install code2lora` gives you a terminal assistant that builds an adapter for any Python repository on a laptop CPU and runs with no internet connection.
>
> Since September I've interviewed 50–60 engineers and engineering leaders, mostly in security-sensitive companies, and 14 came back asking how to integrate it into their workflow. [N] design-partner pilots are [scheduled / running]: one team, one repository, one week of real use, then we measure accuracy, latency and GPU load together. No revenue yet.

**How long have each of you been working on this? How much of that has been full-time? Please explain.**

> Since January 2026, about ten months. January to June was full-time research at the University of Waterloo [confirm program and status], ending in the paper and the open-source CLI. Since September I've been doing customer discovery [in incubator name] while building the enterprise version, [full-time / X hours a week].

**What tech stack are you using, or planning to use, to build this product? Include AI models and AI coding tools you use.**

> Python and PyTorch, with Hugging Face Transformers and PEFT. Base model: Qwen2.5-Coder-1.5B (open weights). Repository encoder: Qwen3-Embedding-0.6B. The hypernetwork comes in two versions: a snapshot generator, and a GRU over per-commit diff embeddings that updates the adapter incrementally. Serving uses llama.cpp with 4-bit GGUF on CPU, or bitsandbytes 4/8-bit on GPU. Training runs on H100s on Digital Research Alliance of Canada clusters (SLURM), with Weights & Biases for tracking. Distribution is through PyPI and Hugging Face. I write code in Cursor with Claude models [add any others].

**Are people using your product?**

Answer **Yes** only if at least one team outside your lab has run it on its own repository.

> Yes. The free CLI is public on PyPI and Hugging Face, and [N] teams have run it on their own repositories in design-partner pilots. Nobody is paying yet.

If no team has run it yet, answer **No** and use this for the follow-up:

> **When will you have a version people can use?** The CLI is usable today (`pip install code2lora`). The on-prem enterprise version for pilots ships on [date].

**Do you have revenue?** No.

**If you are applying with the same idea as a previous batch...** Leave blank if this is your first application.

**If you have already participated or committed to participate in an incubator, accelerator or pre-accelerator program, please tell us about it.**

> [Program name] at [organization], since September 2026, [no equity taken]. It gave me structure for customer discovery: weekly interview targets and mentor meetings on pricing, fundraising and choosing a first market.

## Idea

**Why did you pick this idea to work on? Do you have domain expertise in this area? How do you know people need what you're making?**

> It came out of my research. I spent 2026 on one question: how do you put a repository's knowledge into a model without pasting it into every prompt or retraining for every repository? I built the benchmark, the method and every baseline, and the method beat both retrieval and fine-tuning.
>
> Then I spent two months talking to the people who would use it. Of 50–60 engineers and engineering leaders, the clearest pattern was that cost matters, but security decides. Teams in regulated industries either can't send their most sensitive code to hosted AI, or already run Qwen-class models on their own GPUs and are disappointed because those models don't know their code. 14 of them came back asking how to integrate Code2LoRA. Several told me the real blocker is trust: the security, platform and engineering leads all have to be comfortable before anything gets installed. That's why everything runs inside their network, and why the method and checkpoints are public, so their security team can read exactly what runs.

**Who are your competitors? What do you understand about your business that they don't?**

> Self-hosted coding assistants: Tabnine Enterprise, Sourcegraph Cody, Refact.ai, and the do-it-yourself route of Continue or Cline with Ollama. GitHub Copilot and Augment are cloud-first and largely out of reach for fully air-gapped teams. On the research side, Sakana's Text-to-LoRA and Doc-to-LoRA generate adapters from text, but not from code repositories or commit histories.
>
> What I understand is that inside an air gap, three things are fixed. The GPUs are fixed because procurement takes months. The approved model is fixed because every new model needs a security review. The ML staff is fixed because there's almost none. The only thing that changes every day is the code. Competitors make on-prem models "know your code" with retrieval, which spends the fixed GPUs re-sending code on every request, or with fine-tuning, which needs ML staff and creates new models to re-approve. We keep the approved base model and add an adapter per repository, generated on CPU in milliseconds and updated per commit. Separate adapters per project also give these customers something they already think in: need-to-know. A team only loads the knowledge it's cleared for.

**How do or will you make money? How much could you make?**

> Annual on-prem licenses priced per engineer, with a premium for air-gapped deployment and support. A typical first customer, 100 engineers at about $40 per seat per month plus a deployment fee, is $50–100K a year. Later we'll add OEM licensing to coding-tool vendors who need per-customer adaptation inside their own products.
>
> There are about 27M professional developers. I estimate about 15%, roughly 4M, work where code can't go to cloud AI: defense, government, banking, healthcare, energy and critical infrastructure. At about $500 per seat per year, that's around $2B a year in seats alone. The same method also works on what else sits behind those walls, like regulations, manuals and internal documentation, which is a much larger market.

Before submitting, check the 15% share and the $40 seat price against a source, or keep the "I estimate" wording.

**If you had any other ideas you considered applying with, please list them.**

> 1. **Document-to-adapter for regulated organizations.** Compile standard operating procedures, regulations, clinical protocols and maintenance manuals into adapters for on-prem models, using the same hypernetwork with a different input.
> 2. **Adapters as access control.** One approved on-prem model, with knowledge adapters swapped by clearance level, client or project, so need-to-know is enforced by which weights are loaded.
> 3. **Continuously adapting agents.** Models that update their own weights from the environment they work in, not only from code.
> 4. **Brand adapters for agencies.** One adapter per client brand, so marketing teams get on-brand output without long style prompts.

## Equity

**Have you formed any legal entity yet?** [Yes / No]

**If not formed: planned equity breakdown.**

> - Liliana Hotsko, founder and CEO: 84%, vesting over four years with a one-year cliff.
> - Pengyu Nie, professor at the University of Waterloo, research supervisor and advisor: 3%.
> - Yuntian Deng, professor at the University of Waterloo, research supervisor and advisor: 3%.
> - Employee option pool: 10%.
>
> I plan to incorporate as a Delaware C-corp. Professors Nie and Deng supervised the research Code2LoRA is built on and co-authored the paper. That's more than typical advisors contribute, so their shares are larger than usual advisor grants. They'll keep advising on the method and on new models and languages. Their shares vest over [two to four] years, and their agreements assign to the company any rights they have in the research. They are advisors, not cofounders, and won't work on the company full-time. A cofounder with enterprise or regulated-industry sales experience would receive a significant share from my stake, on the same four-year vesting.

**Have you taken any investment yet?** [No]. If you've received grants or compute credits, mention them in "How far along are you?" as non-dilutive support.

**Are you currently fundraising?** [No / Yes]

## Curious

**What convinced you to apply to Y Combinator? Did someone encourage you to apply? Have you been to any YC events?**

> The "AI for the Air-Gapped Economy" request reads like a summary of my interviews: people love AI coding tools and can't use the best ones on their most sensitive code. [Name], [role], encouraged me to apply. [Add any YC events, Startup School or office hours.]

**How did you hear about Y Combinator?** [Your answer]

## Batch preference

Winter 2027.

\newpage

# Founder video (60 seconds)

## What makes this video work

The founder video rarely gets anyone accepted on its own, but a forgettable or rehearsed one can hurt. Partners watch it to answer one question: *can this person explain clearly, with conviction, in their own words?* A video they remember the next day does three things:

1. **It opens on a problem every engineer recognizes.** AI models don't know your codebase, so we either stuff huge amounts of code into every prompt or fine-tune. It comes right after a one-line introduction.
2. **It has one line they could repeat to another partner.** Ours: *"You don't explain your code every time. You teach it once."*
3. **It shows something you learned.** Fifty conversations told you who needs this most. That's the bridge from the technology to the air-gapped market.

Everything else stays plain: you, talking, in a real place, for under a minute. That's YC's rule, and it's also what works.

## The pitch (recommended)

Plain YC style: short sentences, no jargon, specific numbers, and what the company does in the second sentence. It keeps the structure of Kernel's accepted video. Time every take.

> Hi, I'm Liliana Hotsko, founder of Code2LoRA. We make AI coding models know your company's code.
>
> Today's coding assistants don't actually know your code. On every request, they search your repo and paste chunks of it into the prompt. That's slow, it's expensive, and your code goes to someone else's servers.
>
> Banks, defense contractors and hospitals can't allow that for their most sensitive code. So they run models on their own hardware, and those models know nothing about it.
>
> Code2LoRA reads a repository and turns it into a small add-on for the model. No training, no extra prompt tokens, updated on every commit, fully offline. On 604 real repositories, it's 16 points more accurate than search-and-paste, and it beats fine-tuning too.
>
> I led the research at Waterloo and built the product. I've talked to over fifty engineers, and fourteen came back asking how to integrate it.
>
> Every company will want AI that knows its own code. We're starting with the companies whose code can't leave the building.

### What makes this YC style

- **Sentence two passes the "explain it to your parents" test.** "We make AI coding models know your company's code." No "hypernetwork," "LoRA," "weights" or "context window."
- **The problem is something a partner can picture:** search your repo, paste chunks into the prompt, on every request. It's slow, expensive, and your code leaves.
- **The product is a list of plain specs, not adjectives:** no training, no extra prompt tokens, every commit, fully offline. This is the YC version of Kernel's "under 20 milliseconds."
- **One hard number with a unit:** "16 points more accurate." YC partners trust a specific number more than "significantly better."
- **Traction in one plain sentence:** over fifty engineers, and fourteen came back.
- **The vision is short and believable:** "Every company will want AI that knows its own code." The last line ties it to the request for startups: code that can't leave the building.
- **No metaphors, slogans or hype.** It ends on what you're doing, not on a tagline.

### Fact check

- **"Search your repo and paste chunks of it into the prompt."** That's retrieval; in our benchmark it adds 1,536 or more tokens per request. Agent tools re-read files the same way. True.
- **"Your code goes to someone else's servers."** True for any cloud assistant.
- **"Can't allow that for their most sensitive code."** It's scoped to the most sensitive code, because these companies do use AI elsewhere. True.
- **"No training… no extra prompt tokens… updated on every commit… fully offline."** These are the hypernetwork, adapters in the weights, the Live engine and `C2L_OFFLINE=1`. True.
- **"16 points more accurate than search-and-paste."** 63.8% vs. 47.6% exact match on unseen repositories. True.
- **"It beats fine-tuning too."** 63.8% vs. 51.4% for full fine-tuning and 54.1% for fine-tuning plus retrieval. True.
- **"Over fifty engineers, fourteen came back asking how to integrate it."** Your notes: talked to 50–60 potential users, and 14 reached out asking how to apply or integrate it. True.
- **"I led the research and built the product."** It's consistent with the co-authored paper and the advisor equity.

### The six beats

1. **Who and what (0:00–0:06).** Liliana, Code2LoRA. "We make AI coding models know your company's code."
2. **The problem (0:06–0:18).** Assistants don't know your code. They search and paste on every request: slow, expensive, and your code leaves.
3. **Who it hurts most (0:18–0:26).** Banks, defense, hospitals: can't allow it for sensitive code. Their own models know nothing.
4. **The product (0:26–0:42).** Repository to small add-on. No training, no extra tokens, every commit, offline. 16 points better than search-and-paste, and beats fine-tuning.
5. **Traction (0:42–0:50).** Led the research at Waterloo, built the product. Fifty-plus engineers, fourteen came back.
6. **Vision (0:50–0:58).** Every company will want AI that knows its own code. Starting with code that can't leave the building.

### Cue card

> **KNOW YOUR CODE · SEARCH + PASTE EVERY REQUEST · SLOW, $$, CODE LEAVES · BANKS/DEFENSE/HOSPITALS · REPO → ADD-ON · NO TRAINING · NO TOKENS · EVERY COMMIT · OFFLINE · +16, BEATS FINE-TUNING · 50+ → 14 · EVERY COMPANY · CAN'T LEAVE THE BUILDING**

### If a take runs over 60 seconds

Cut in this order:

1. "That's slow, it's expensive, and your code goes to someone else's servers," shortened to "That's slow and expensive."
2. "and it beats fine-tuning too"
3. "contractors," leaving "Banks, defense and hospitals"

Never cut the 16 points, the fourteen engineers or the last line.

## Alternative: the contrarian version

Use this if you'd rather open with a bold claim than the classic structure. This version takes a position. YC funds founders who see something the rest of the industry doesn't, and the strongest thing you can say in 60 seconds is a contrarian claim you can back with published results. About 145 words, or 55 seconds, which leaves room for the pauses that make it land.

> Everyone in AI is racing to build bigger context windows, so models can re-read your entire codebase on every request. *[beat]* I think that's the wrong direction. A model shouldn't re-read your code. *[pause]* It should know it.
>
> I'm Liliana Hotsko, an ML researcher at Waterloo, and that's what Code2LoRA does. It compiles a codebase straight into the model's weights, with no training run and no giant prompts, and updates with every commit. On 604 real repositories, it beats both retrieval and fine-tuning.
>
> Fifty conversations told me who needs it first: teams whose code can't leave the building. They're stuck with self-hosted models that know nothing about their code. With Code2LoRA, the code never leaves. *[pause]* The AI learns it anyway.
>
> I led the research and built the product myself. Fourteen of the people I talked to asked how to integrate it.
>
> Context windows are a workaround. *[beat]* Code2LoRA is the fix.

### Why this one hits harder

- **It opens with a position, not a problem.** "I think that's the wrong direction" is the sentence a partner remembers, because almost nobody says it, and you have a paper behind it.
- **"A model shouldn't re-read your code. It should know it."** is the whole company in nine words. It's also the technical idea: knowledge in the weights, not in the prompt.
- **Your name comes after the hook.** By second 12 the partner already wants to know who's saying this.
- **The air-gapped market is "who needs it first,"** not the whole story. That frames the company as bigger than one niche while still fitting the request for startups exactly.
- **It ends on a verdict.** "Context windows are a workaround. Code2LoRA is the fix." It mirrors the opening, so the minute feels finished. Say it slowly and don't smile until after the last word.

### Be ready to defend the claim

A contrarian opening invites the obvious follow-up in the interview, so have the answer ready:

> **"Won't long context just win?"** Even when context is cheap, re-reading costs compute and latency on every request. On a fixed on-prem GPU that's the bottleneck. And in our results, knowledge in the weights was more accurate than retrieved text: 63.8% vs. 47.6%. Long context is how you read something once. Weights are how you know it.

### Fact check (only what's new compared with the measured version)

- **"Everyone in AI is racing to build bigger context windows."** Frontier models went from thousands to millions of tokens of context in two years. It's a fair characterization of the trend.
- **"Compiles a codebase straight into the model's weights."** The adapter is a LoRA, a low-rank update added to the model's weights. It's accurate in plain language. If asked: "a small adapter on the weights, generated by a hypernetwork."
- **"Beats both retrieval and fine-tuning."** On unseen repositories: 63.8% vs. 47.6% for retrieval, 51.4% for full fine-tuning and 54.1% for fine-tuning plus retrieval. True.
- **"Code2LoRA is the fix."** This is conviction, not a measurement, and it's clearly framed as your view. That's allowed, and it's what the video is for.

### The five beats

1. **The position (0:00–0:12).** Everyone's racing to bigger context windows to re-read your codebase. Wrong direction. **"It shouldn't re-read your code. It should know it."**
2. **Me and the proof (0:12–0:28).** Liliana, ML researcher at Waterloo. Compiles into the weights; no training, no giant prompts; every commit. Beats retrieval and fine-tuning on 604 repositories.
3. **Who needs it first (0:28–0:40).** Fifty conversations; code that can't leave the building; self-hosted models know nothing. **"The code never leaves. The AI learns it anyway."**
4. **Traction (0:40–0:47).** Led the research, built the product myself. Fourteen people asked how to integrate.
5. **Verdict (0:47–0:55).** **"Context windows are a workaround. Code2LoRA is the fix."**

### Cue card

> **BIGGER CONTEXT = WRONG DIRECTION · RE-READ vs KNOW · ME, WATERLOO · INTO THE WEIGHTS · BEATS BOTH, 604 · CAN'T LEAVE THE BUILDING · LEARNS IT ANYWAY · LED IT, BUILT IT, 14 · WORKAROUND vs FIX**

### Delivery for a contrarian pitch

- **Say "I think that's the wrong direction" slowly and calmly, looking straight at the lens.** Conviction reads as calm, not loud.
- **Don't rush the two short lines,** "It should know it" and "Code2LoRA is the fix." The silence before each one does the work.
- **Speed up a little through the proof and traction lines,** then slow down again for the close. That contrast in pace is what makes a talking-head video feel alive.
- **Don't hedge.** Leave out "kind of," "basically," "we're trying to" and "hopefully." Say each line as a fact, because it is one.

## Alternative: the measured version

Use this version if the contrarian opening doesn't feel natural on camera. It's safer and still strong. This was the earlier version to record. It's about 160 words, which is 58–62 seconds at an energetic pace. Every sentence was checked against three things: what a partner who has never heard of you understands on first listen, whether the claim is literally true, and whether it matches the written application word for word.

> Every AI coding model has the same blind spot: it doesn't know your codebase. So we stuff huge chunks of code into every request. Or we fine-tune it, which is slow, expensive, and stale by the next commit.
>
> I'm Liliana Hotsko, an ML researcher at Waterloo, and I built Code2LoRA to do neither. It compiles a codebase into a small add-on to the model's weights, with no training run, and updates it with every commit. You don't explain your code every time. *[pause]* You teach it once. And on 604 real repositories, it's more accurate than both.
>
> Fifty conversations taught me who needs it most: teams whose code can't leave the building. Their own models know nothing about their code. With Code2LoRA, the code never leaves. *[pause]* The AI learns it anyway.
>
> I led the research and built the product myself. Fourteen of the people I talked to asked how to integrate it.
>
> Every model should know the code it's working on. I'm making that the default.

**If a take runs over 60 seconds,** cut in this order:

1. "on 604 real repositories" (keep "it's more accurate than both")
2. "an ML researcher at Waterloo"
3. "which is slow, expensive, and stale by the next commit," replaced with just "which goes stale."

Never cut "You teach it once," "The AI learns it anyway" or the fourteen people.

### Why each line is there

- **"Every AI coding model has the same blind spot."** It opens on a problem every partner has felt, technical or not. It names the category (AI coding) and the gap (your codebase) in nine words.
- **"Stuff huge chunks of code into every request… or fine-tune."** These are the two alternatives, so the partner already knows what you're replacing before you say your name.
- **"An ML researcher at Waterloo."** YC asks you to introduce yourself. Four words establish that you're technical, at a strong school, and this came out of research.
- **"Compiles a codebase into a small add-on to the model's weights, with no training run."** This is the technical idea in plain words: knowledge goes into the weights, not the prompt, with no per-repository training. "Compiles" is the website's verb, so the video and the site match.
- **"You don't explain your code every time. You teach it once."** This is the line a partner can repeat in the group discussion. The pause before the second half is what makes it land.
- **"More accurate than both."** Without it, the idea sounds like a cost trick. With it, the idea is simply better.
- **"Fifty conversations taught me who needs it most."** It shows you went out and learned from users, and it's the bridge to the air-gapped request for startups. "Can't leave the building" echoes the request's own words: "running entirely inside their own building."
- **"I led the research and built the product myself."** It's true, and it matches the application: your supervisors co-authored the paper and you wrote all the product code. Partners cross-check.
- **"Every model should know the code it's working on."** A one-sentence vision that's bigger than one feature. "I'm making that the default" ends on intent, not on asking for anything.

### Fact check (every claim, with its source)

- **"Huge chunks of code into every request."** Retrieval adds 1,536 or more tokens per request in our benchmark, and agent tools add far more. True.
- **"Fine-tune… slow, expensive, stale by the next commit."** Full fine-tuning takes about 4 hours on GPUs, a per-repository LoRA about 5 minutes of GPU time each, and both must be redone after code changes. True.
- **"With no training run."** The hypernetwork is trained once; a new repository needs no training. True.
- **"Updates it with every commit."** The Live engine does incremental per-commit updates. True.
- **"On 604 real repositories, more accurate than both."** On unseen repositories: 63.8%, vs. 47.6% for retrieval, 51.4% for full fine-tuning and 54.1% for fine-tuning plus retrieval. True. If asked, add: "on test-assertion completion, with a 1.5B model."
- **"Fifty conversations."** 50–60 interviews. True.
- **"Fourteen of the people I talked to asked how to integrate it."** Your notes say 14 reached out asking how it could be applied or integrated. True as worded. Don't say "are integrating it."
- **"I led the research and built the product myself."** You're first author and wrote all product code. True, and consistent with the co-authors and equity.

Words that were removed on purpose:

- **"In milliseconds."** Adapter generation takes milliseconds, but `/adapt` on a laptop takes minutes, so a partner who tries the CLI would see a mismatch.
- **"On my own" or "alone."** It contradicts the co-authored paper.
- **"Banks and defense."** It's in the written application, where you name sectors as a market, not as people you interviewed.

**Optional real quote.** If one specific interviewee said something memorable, put their actual words after "who needs it most," for example *"One security lead told me, '[their real words].'"* Use it only if it's real and the take still fits in 60 seconds.

### The five beats (record from these)

1. **The problem (0:00–0:10).** Blind spot: doesn't know your codebase. Stuff huge chunks into every request, or fine-tune: slow, expensive, stale.
2. **Me and the fix (0:10–0:30).** "Liliana, ML researcher at Waterloo, built Code2LoRA to do neither." Compiles into the weights, no training run, every commit. **"You don't explain your code every time. You teach it once."** More accurate than both.
3. **Who needs it (0:30–0:42).** Fifty conversations; code that can't leave the building; their models know nothing. **"The code never leaves. The AI learns it anyway."**
4. **Proof (0:42–0:50).** Led the research, built the product myself, 14 people asked how to integrate.
5. **Close (0:50–0:58).** "Every model should know the code it's working on. I'm making that the default."

### Cue card

Put this on a sticky note directly under the lens:

> **BLIND SPOT · STUFF IT OR FINE-TUNE · ME, WATERLOO, NEITHER · INTO THE WEIGHTS, NO TRAINING · EXPLAIN EVERY TIME / TEACH ONCE · MORE ACCURATE THAN BOTH · CAN'T LEAVE THE BUILDING · LEARNS IT ANYWAY · LED IT, BUILT IT, 14 TEAMS · EVERY MODEL SHOULD KNOW ITS CODE**

## Before the final take

- [ ] You can say the five beats from memory, in a different order of words each time, without stopping.
- [ ] Every take you keep is under 60 seconds by the phone's timer, not by feel.
- [ ] You've watched the take with the sound off. Do you look convinced? Then with your eyes closed. Do you sound convinced?
- [ ] Three people who don't know the project passed the next-day test (see below).
- [ ] The same numbers appear in the video and the application: fifty-plus engineers, fourteen who came back, 604 repositories.
- [ ] Nothing in the frame except you: no logo, slide, screen or caption.

## Other openings to try

These openings belong to the measured version. The recommended pitch opens with the context-window position instead.

- **The default:** "Every AI coding model has the same blind spot: it doesn't know your codebase."
- **The amnesia picture:** "Today's AI coding tools are like a brilliant new hire with amnesia. Every time you ask a question, you have to hand them the whole codebase again." This is the most visual opening, so test it.
- **Your research question:** "When I started my research, I asked one question: why do we keep re-explaining the same codebase to the model on every request?" It shows that the company came out of real research.

## Delivery

- **Record standing up.** Your voice gets more energy, and you'll gesture naturally.
- **Use about 20% more energy than feels normal.** Video flattens people, so what feels like too much reads as confident.
- **Pause before "You teach it once."** A one-second silence is what makes the line stick. Do the same before "The AI learns it anyway."
- **Smile on the first and last line.** Be serious in the middle.
- **Look at the lens,** not at your face on the screen. Keep the camera at eye level and frame from the chest up.
- **Film where you actually work:** your lab desk, or a whiteboard covered in your own math behind you. It quietly says "researcher who builds" without a word. It's still only you talking.

## Don't

- **No stunts:** no turning off Wi-Fi on camera, props, product shots, slides, music, captions or edits. YC asks for nothing but founders talking, and anything else reads as a promo. Save the offline proof for the demo video.
- **No jargon:** no "hypernetwork," "LoRA," "RAG," "exact match" or "parameter-efficient." Say "add-on for the model."
- **No credential list.** One line, "I led the research and built the product myself," is enough. The application has the rest.
- **Don't read it.** Reviewers can see eyes tracking text.

## Rehearse and test

1. Read the final script aloud three times. Then put it away and say it from the five beats, letting the wording change.
2. Record eight to ten takes in a row. By take four or five you'll sound like yourself.
3. Pick the take where you sound most convinced, not the most polished. A small stumble is fine.
4. **Run the next-day test:** show your top two takes to three people who don't know the project. The next day, ask what they remember. If someone repeats "you teach it once," "the AI learns it anyway" or "a new hire with amnesia," you're done. If they don't remember anything, raise the energy or try another opening.

## Recording checklist

- Under 60 seconds and under 100 MB; a phone at 1080p is enough.
- One continuous take, with no cuts.
- A quiet room, with light in front of you rather than behind.
- Only you on screen and only your voice.

\newpage

# Demo video shot list (90–120 seconds)

The goal is one claim, proven on camera: **it knows your code, and nothing leaves the machine.**

1. **0:00–0:10, the offline proof.** Turn Wi-Fi off on screen. Run `export C2L_OFFLINE=1`. Voiceover: "This laptop is offline. This is how our customers work."
2. **0:10–0:25, a private repository.** `cd` into a real Python repository that isn't on GitHub, or one created after the model's training cutoff. Voiceover: "This model has never seen this code."
3. **0:25–0:40, the base model fails.** Ask a repository-specific question or assertion with no adapter loaded. It answers generically or wrong.
4. **0:40–1:00, compile the repository.** Run `c2lt`, then `/adapt`. Show the elapsed time and the adapter file size. Voiceover: "It walks the git history on CPU and writes an adapter. No training, and no GPU needed for this step."
5. **1:00–1:20, the same question again.** Now the answer is correct and uses the repository's real names. Point out on screen that the prompt is the same length as before.
6. **1:20–1:35, the commit loop.** Make a small commit and run `/adapt` again. Show that only the new diff is processed.
7. **1:35–1:50, close.** Show the 63.8% vs. 47.6% result and code2lora.app on screen. Voiceover: "Open-weight models that know your code, inside your walls."

Record the screen at 1080p, put in captions, cut any waiting time, and keep the file under 100 MB.

\newpage

# Interview preparation

The YC interview is 10 minutes of fast questions. Answer in one or two sentences, then stop. Partners will ask for more if they want it.

**What do you do?**
Code2LoRA makes self-hosted coding models know your codebase. It's for teams that can't send code to an AI API.

**Who's your first customer, specifically?**
A 20–500-engineer Python team at a defense, fintech, medical-device or security company that already runs, or wants to run, open-weight models on its own GPUs. [Name the furthest-along pilot.]

**Who signs the check, and how long does it take?**
The VP of Engineering or the CTO pays; security approves. Pilots take one week. A paid deal is [N] months for mid-size companies, and longer for defense. That's why we start with mid-size regulated companies, not primes.

**Why can't Tabnine or Sourcegraph do this?**
They make on-prem models know your code through retrieval or per-customer fine-tuning. Our adapters are generated in milliseconds, update per commit, and add zero prompt tokens, which comes from a published research result. They could license or copy the idea. We're 10 months ahead on the method and the data.

**Does it work beyond a 1.5B model? Beyond Python?**
Published results are on 1.5B and Python. [7B result, if run.] The hypernetwork is model-agnostic, and design partners decide which language comes next.

**How does it get into an air-gapped network?**
An offline bundle containing the package, weights and llama.cpp, with checksums and a software bill of materials. You install it once, and nothing calls out after that. [Confirm it's shipped.]

**What happens when context windows get huge and cheap?**
Re-reading still costs compute and latency on every request, and inside an air gap the GPUs are fixed, so that's the bottleneck. In our results, knowledge in the weights was also more accurate than retrieved text: 63.8% vs. 47.6%. Long context is how a model reads something once. Weights are how it knows it.

**Won't frontier labs just ship on-prem models?**
Some will. Any model they ship on-prem still doesn't know your code. We're a layer on top of whichever open or on-prem model the customer approves.

**What's the biggest risk?**
Sales speed in regulated markets. That's why I'm looking for a cofounder who has sold there, and why we start with mid-size companies that decide in weeks.

**Why are you the right person?**
I led the research, built the benchmark, and built and shipped the product myself in ten months. I've already done the hardest technical part.

**Why a solo founder?**
The research had to come first. Now that it works, I'm recruiting a commercial cofounder from regulated-industry sales [status].

**Why do your supervisors have equity? Do they own the IP?**
Professors Nie and Deng supervised and co-authored the research the company is built on, so they get 3% each, more than a typical advisor. They're advisors, not cofounders, and their shares vest. Their agreements assign any rights they have in the research to the company, and Waterloo's policy gives ownership to the creators, so the company owns the IP cleanly. [Confirm once signed.]

**Six percent to two professors who aren't full-time. Isn't that a lot?**
It's what their contribution to the core method is worth, and it vests. Giving it now, in writing, also removes any IP question later. I keep 84%, and a cofounder's share comes from my stake.

**What would you do with the money?**
Hire two engineers to ship the enterprise version and support for a second language, and convert design-partner pilots into the first three paying customers.

**What's your goal by Demo Day?**
[Three paid pilots / $X in annual recurring revenue], support for a 7B model and a second language, and an offline installer that has passed one customer's security review.

\newpage

# Before you submit

These are ordered by impact. The first three change how a partner reads the application.

1. **Get at least one regulated team running a pilot**, or a signed letter of intent. Then put the count in "How far along are you?" and answer "Are people using your product?" with Yes.
2. **Ship the offline bundle**: package, weights and llama.cpp, with checksums, a software bill of materials and a one-page security note. It turns the strongest air-gap claim into something a buyer can check.
3. **Change the first screen of code2lora.app to say on-prem / air-gapped.** Reviewers will click it. It currently leads with token cost for four buyer types.
4. **Run Qwen2.5-Coder-7B once.** It's the first question any technical partner will ask.
5. **Put the 3% / 3% in writing with Professors Nie and Deng** before you submit. Each agreement should cover the shares, vesting and the assignment of their rights in the research. 3% each is above the typical 0.25–1% advisor grant. It's defensible because they co-authored the core research, but only if it **vests**. Use two to four years, monthly; standard advisor templates such as the Founder Institute's FAST are written for smaller grants, so ask a startup lawyer to adapt one. Keep their title as advisor, not cofounder. Also get written IP confirmation from co-author **Yinxi Li**, who has no equity. The University of Waterloo's policy generally gives ownership to the creators, but investors will want it in writing.
6. **Record both videos.** Use the talking points for the founder video and the shot list for the demo.
7. **Fill every bracket.** Search this document for `[` before pasting.
8. **Submit early.** YC reads applications as they arrive. You can update an application after submitting, and new progress is a good reason to.

## Facts to fill in

- What Yinxi Li contributed, and whether anyone besides you wrote product code.
- The vesting period for Professors Nie and Deng, and whether their agreements are signed.
- Student status and how many hours per week are full-time.
- The incubator's name, start date and equity terms.
- The number of pilots and letters of intent.
- Who encouraged you to apply, and any YC events.
- Visa status and willingness to move to San Francisco.
- Legal entity, grants, credits and any investment.
- The 7B result, if you run it.
