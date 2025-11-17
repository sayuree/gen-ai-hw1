#!/usr/bin/env python3
"""Build statistics linking vocabulary terms to sections in the report.

This script contains the two documents (vocab and report) embedded from the attachments,
parses report sections, counts explicit and implicit mentions per section, and writes
data/stats.json that the visualization reads.

Run: python3 scripts/analyze.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "data"
OUT.mkdir(exist_ok=True)

# Vocabulary terms (canonical)
TERMS = [
    "LLM",
    "Generative AI",
    "Token",
    "Context window",
    "Hallucination",
    "Prompt engineering",
    "AI Agent",
    "Fine-tuning",
    "Multimodal systems",
    "Few-shot learning",
    "Zero-shot learning",
]

# Synonyms / implicit tokens used to detect related mentions in the report
SYNONYMS = {
    "LLM": ["large language model", "language model", "gpt-4", "codex", "chatgpt", "gpt", "claude", "gemini"],
    "Generative AI": ["generative", "generative models", "generative design", "generative text", "generative image"],
    "Token": ["token", "tokens", "tokenization", "tokenizer"],
    "Context window": ["context window", "context", "conversation history", "context length", "attention"],
    "Hallucination": ["hallucination", "hallucinations", "misleading", "incorrect", "fabricat"],
    "Prompt engineering": ["prompt engineering", "prompt", "prompts", "prompting"],
    "AI Agent": ["agent", "agents", "assistant", "ai agent"],
    "Fine-tuning": ["fine-tuning", "fine tuning", "fine-tuned", "rlhf", "reinforcement learning from human feedback"],
    "Multimodal systems": ["multimodal", "image", "video", "audio", "text-to-image", "vision"],
    "Few-shot learning": ["few-shot", "few shot", "few-shot learning", "few examples", "in-context learning"],
    "Zero-shot learning": ["zero-shot", "zero shot", "zero-shot learning"],
}

# The report text (embedded from attachment)
REPORT = r"""
# Generative AI Applications — Research Summary

This document summarizes major generative AI application areas. Each case includes business value, technical challenges, weak points, and representative existing implementations.

---

## 1. Text / Content Generation

Generative text models automate creation of marketing copy, articles, product descriptions, and customer communications, delivering faster content production and consistent tone at scale. Business value comes from reduced time-to-market, lower content costs, and personalized messaging that can improve engagement and conversion.

Technical challenges include controlling factuality and hallucinations, maintaining brand voice reliably, and content filtering for safety/compliance. Weak points are susceptibility to incorrect or biased output, prompt sensitivity, and copyright/ownership ambiguity.

- OpenAI GPT-4 — https://openai.com/product/gpt-4 — General-purpose large language model used for wide-ranging text generation and assistants.
- Jasper — https://www.jasper.ai/ — Marketing-focused generative writing tool with templates and brand controls.
- Copy.ai — https://www.copy.ai/ — Short-form content generation for ads, social posts, and product copy.

---

## 2. Code Generation and Programming Assistants

AI-assisted code generation speeds development by suggesting snippets, auto-completing code, generating tests, and translating between languages—reducing repetitive work and onboarding time for developers.

Challenges include ensuring correctness, security (vulnerable patterns), and integration with complex codebases. Weak points are hallucinated APIs, licensing concerns for training data, and the need for human review of produced code.

- GitHub Copilot — https://github.com/features/copilot — Editor-integrated AI pair programmer that suggests code completions and snippets.
- OpenAI Codex — https://openai.com/blog/openai-codex — Model specialized for translating natural language to code and powering programming assistants.
- Tabnine — https://www.tabnine.com/ — AI-powered code completion focused on team models and local inference.

---

## 3. Image Generation and Creative Media

Image generative models create visuals, concept art, and marketing assets on demand, accelerating creative workflows and lowering costs for prototyping and content production.

Technical challenges include fine-grained control of composition, consistent multi-image identity preservation, and managing copyrighted/trademarked content. Weak points include hallucinated details, inconsistency across frames, and ethical/ownership concerns.

- DALL·E 2 — https://openai.com/dall-e-2 — Text-to-image model for photorealistic and stylized image generation.
- Midjourney — https://www.midjourney.com/ — Community-driven image generation service focusing on artistic styles.
- Stable Diffusion (Stability AI) — https://stability.ai/ — Open-source image synthesis model enabling local deployment and customization.

---

## 4. Conversational Agents and Virtual Assistants

Generative conversational agents automate customer support, sales, and internal help desks, offering 24/7 availability, scalable interactions, and faster resolution times.

Challenges are maintaining context in long dialogues, grounding responses in up-to-date knowledge, and reliable escalation to humans. Weak points include potential for misinformation, lack of emotional intelligence, and difficulty handling adversarial inputs.

- ChatGPT — https://chat.openai.com/ — Conversational assistant for general-purpose Q&A and task guidance.
- Google Dialogflow — https://cloud.google.com/dialogflow — Platform for building intent-driven conversational interfaces.
- Rasa — https://rasa.com/ — Open-source framework for building contextual AI assistants with local control.

---

## 5. Speech Synthesis and Voice Cloning

Text-to-speech and voice cloning enable personalized audio content, automated voice agents, and accessibility features; value includes scalable voice delivery and localization.

Technical challenges include natural prosody modeling, speaker adaptation with few samples, and prevention of misuse (deepfakes). Weak points are synthetic voice detectability, ethical misuse risks, and licensing of cloned voices.

- ElevenLabs — https://elevenlabs.io/ — High-quality text-to-speech and voice cloning with expressive control.
- Amazon Polly — https://aws.amazon.com/polly/ — Managed TTS service with multiple voices and languages.
- Google WaveNet (Cloud TTS) — https://cloud.google.com/text-to-speech — Neural TTS providing natural-sounding speech synthesis.

---

## 6. Personalization & Recommendation Systems

Generative and representation-learning methods create tailored experiences—personalized feeds, dynamic content, and recommendations—improving engagement and monetization.

Challenges include modeling sparse signals, fairness and filter-bubble effects, and privacy-preserving personalization. Weak points are echo chambers, data drift, and complexity in evaluating long-term user impact.

- Amazon Personalize — https://aws.amazon.com/personalize/ — Managed personalization and recommendation service.
- Microsoft Recommenders — https://github.com/microsoft/recommenders — Open-source toolkit and examples for building recommender systems.
- LensKit — https://github.com/lenskit/lenskit — Research-oriented recommendation library for experimentation.

---

## 7. Drug Discovery and Molecular Design

Generative models propose novel molecular structures and predict properties, accelerating lead discovery, reducing lab experiments, and enabling targeted molecule design.

Technical challenges include accurate property prediction, integrating domain constraints, and bridging in silico results to biological efficacy. Weak points are limited biological generalization, long validation cycles, and high cost of wet-lab confirmation.

- AlphaFold (DeepMind) — https://deepmind.com/research/case-studies/alphafold — Protein structure prediction enabling downstream drug research.
- Atomwise — https://www.atomwise.com/ — AI-driven small-molecule screening and virtual drug discovery.
- Insilico Medicine — https://insilico.com/ — Generative chemistry platform for candidate molecule design.

---

## 8. Data Augmentation and Synthetic Data

Synthetic data generators create labeled datasets for training models where real data is scarce or sensitive, improving model robustness and preserving privacy.

Challenges include generating realistic, unbiased data distributions and validating downstream performance equivalence. Weak points include distributional mismatch to real-world data and potential to reinforce biases present in generators.

- Mostly AI — https://mostly.ai/ — Synthetic data platform focused on tabular data fidelity and privacy.
- Gretel.ai — https://gretel.ai/ — APIs for generating synthetic data and anonymization.
- Synthea — https://synthetichealth.github.io/synthea/ — Open-source synthetic patient data for healthcare research.

---

## 9. Legal, Contract Analysis and Document Automation

Generative AI automates contract review, clause extraction, summarization, and drafting assistance to speed legal workflows and reduce manual review time.

Technical challenges include precise legal language understanding, ensuring no critical omissions, and aligning outputs to jurisdictional requirements. Weak points are liability risks from incorrect summaries and the need for human legal oversight.

- Evisort — https://www.evisort.com/ — Contract analytics and AI-driven document management for legal teams.
- Kira Systems — https://kirasystems.com/ — Machine learning for contract review and clause extraction.
- Luminance — https://www.luminance.com/ — AI platform for legal document review and due diligence.

---

## 10. Generative Design and 3D / CAD Prototyping

Generative design algorithms propose optimized mechanical parts and architectures by exploring trade-offs (weight, strength, cost), accelerating engineering cycles and enabling novel designs.

Challenges include translating generative outputs to manufacturable geometries, integrating material constraints, and interpretability of designs. Weak points are fabrication limitations, simulation fidelity, and design validation overhead.

- Autodesk Generative Design — https://www.autodesk.com/solutions/generative-design — Toolchain for exploring design variants and manufacturing-constrained outputs.
- nTopology — https://ntopology.com/ — Engineering platform for advanced lattice and topology-optimized parts.
- NVIDIA Omniverse/Isaac — https://developer.nvidia.com/omniverse — Simulation and collaborative design environments with generative workflows.

---

Conclusion
Generative AI spans content, code, media, science, and automation, bringing efficiency and new product possibilities while introducing technical, ethical, and operational challenges that require human oversight, robust evaluation, and governance.
"""


def split_sections(report_text):
    # Split at lines that start with '## '
    sections = []
    pattern = re.compile(r"^##\s+([0-9]+)\.\s*(.+)$", re.M)
    last_pos = 0
    last_title = "Intro"
    for m in pattern.finditer(report_text):
        start = m.start()
        if last_pos < start:
            body = report_text[last_pos:start].strip()
            if body:
                sections.append((last_title, body))
        last_title = m.group(2).strip()
        last_pos = m.end()
    # tail
    tail = report_text[last_pos:].strip()
    if tail:
        sections.append((last_title, tail))
    return sections


def count_occurrences(text, patterns):
    t = text.lower()
    total = 0
    for p in patterns:
        # simple substring count
        total += t.count(p.lower())
    return total


def build_stats():
    sections = split_sections(REPORT)
    nodes = []
    links = []

    # Create section nodes
    for i, (title, body) in enumerate(sections):
        nodes.append({"id": f"section:{i}", "label": title, "type": "section"})

    # Create term nodes
    for term in TERMS:
        nodes.append({"id": f"term:{term}", "label": term, "type": "term"})

    # Links term -> section with explicit and implicit counts
    for si, (title, body) in enumerate(sections):
        for term in TERMS:
            # explicit patterns: exact canonical or close forms
            explicit_patterns = [term.lower()]
            if term == "LLM":
                explicit_patterns += ["llm", "large language model", "language model"]
            if term == "Generative AI":
                explicit_patterns += ["generative ai"]
            # implicit synonyms (exclude explicit patterns)
            syns = SYNONYMS.get(term, [])

            explicit = count_occurrences(body, explicit_patterns)
            # implicit counts are synonyms occurrences minus overlapping explicit counts
            implicit = 0
            for s in syns:
                s_low = s.lower()
                if s_low in [p.lower() for p in explicit_patterns]:
                    continue
                implicit += body.lower().count(s_low)

            if explicit or implicit:
                links.append({
                    "source": f"term:{term}",
                    "target": f"section:{si}",
                    "explicit": explicit,
                    "implicit": implicit,
                    "section_label": title,
                    "term_label": term,
                })

    stats = {"nodes": nodes, "links": links}
    outpath = OUT / "stats.json"
    outpath.write_text(json.dumps(stats, indent=2))
    print("Wrote", outpath)


if __name__ == "__main__":
    build_stats()
