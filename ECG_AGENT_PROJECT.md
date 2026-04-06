# Cardio-Agent: Retrieval-Augmented Generation for Explainable ECG Clinical Reporting

## 1. Project Overview & Motivation
Electrocardiogram (ECG) interpretation remains one of the most critical, yet bottlenecked, diagnostic tasks in modern cardiology. While deep learning models currently achieve high mathematical accuracy in classifying discrete cardiovascular diseases, they notoriously operate as "black boxes." Clinicians require more than just binary classifications; they require nuanced, highly-structured, and explainable **long-form clinical reports** that capture rhythm anomalies, spatial heart axis implications, and temporal morphology changes.

Large Language Models (LLMs) excel at generating human-readable clinical texts but are natively incapable of interpreting dense, high-frequency continuous mathematical signals like a 12-lead ECG (an array of 60,000 floating-point voltages). Conversely, Vision Transformers (ViTs) can interpret the geometry of ECG waves flawlessly but struggle to generate fluent, expert-level clinical documentation.

**Cardio-Agent** bridges this gap. By combining the geometric awareness of a heavily fine-tuned Vision Transformer with the autonomous reasoning of a state-of-the-art causal LLM through an innovative **Retrieval-Augmented Generation (RAG)** pipeline, this system autonomously authors expert-level cardiologist reports for novel, unseen ECG signals.

---

## 2. Core Concepts & Theoretical Framework

### A. Geometric Compression (The ViT Encoder)
Instead of forcing an LLM to "read math," we translate the signal into geometry. A standard 10-second, 12-lead ECG is sampled at 500Hz, yielding a tensor of shape `(12, 5000)`. We deploy **CardioFM**, a bespoke Vision Transformer foundation model. 
- **Training Paradigm:** The model is optimized using Masked Autoencoders (MAE) and Cross-Modal Alignment (CMA) with an implicit uncertainty-weighting framework.
- **The Output:** CardioFM compresses the massive 60,000-parameter signal array into a single, dense **128-dimensional point** in Euclidean space (the `[CLS]` token embedding). This vector perfectly encapsulates the underlying pathological geometry of the entire heartbeat.

### B. The Ground-Truth Vector Database (FAISS)
The foundation of the RAG pipeline is a massive, high-speed geometric memory bank constructed using **FAISS** (Facebook AI Similarity Search).
- **The Dataset:** We leverage a meticulously filtered subset of the renowned **MIMIC-IV-ECG** dataset from Beth Israel Deaconess Medical Center, comprising precisely **483,782** completely valid 12-lead ECG recordings.
- **Data Integrity:** Crucially, we reject automated machine-generated algorithm texts (which are noisy and rule-based). Instead, every 128-dim vector in our database is tightly mapped to a `fully_refined_text` ground-truth interpretation **manually written and signed by an expert human cardiologist**.
- **Operation:** When a new patient arrives, their ECG is geometrically encoded, and we perform a normalized Inner-Product mathematical search to instantly retrieve the `Top-K (e.g., 5)` historical patients who had the exact same geometric waveform pathologies.

### C. Artificial Clinical Reasoning (LangGraph Agent)
With the historical reference cases retrieved, the system invokes an autonomous AI reasoning engine driven by a massive Large Language Model (**Qwen2.5-7B-Instruct**).
- The LLM is provided with a system prompt casting it as the Chief Cardiologist.
- Instead of seeing the raw waves, the LLM is fed the *retrieved, ground-truth human reports* of the historically matched patients.
- Using chain-of-thought inductive reasoning, the LLM synthesizes these historical reference notes, extracts the overwhelmingly common pathologies (e.g., *Inferior ST Elevation, Sinus Tachycardia, T-wave inversion in V4-V6*), and constructs a flawless, highly-confident final clinical impression for the new patient. 

---

## 3. System Architecture & Modularity

Cardio-Agent is designed from the ground up for massive production scalability, utilizing a hardened microservice architecture:

1. **Model Context Protocol (MCP):** The heavy-lifting services (Encoding the ViT and Searching the FAISS index) do not block the main AI agent. They are entirely siloed into standardized MCP Tool Servers.
2. **Local vLLM Engine:** The massive Qwen-7B neural network is hosted locally and served asynchronously via standard OpenAI API formatting utilizing `vLLM` high-throughput inferencing, ensuring minimal latency and strict HIPAA compliance (patient data never leaves the cluster).
3. **Asynchronous Orchestration:** The overall agentic pipeline uses `LangGraph`, allowing the LLM to recursively "think," dynamically elect to call the Encoder, review the dimensional data, dynamically target the FAISS RAG server, and then finalize its report seamlessly.

---

## 4. Current Scale & Production Targets
- **Inference Hardware:** Scaled for execution on enterprise-grade clusters (NVIDIA H200 accelerators).
- **Current Vector Space:** 483,782 continuous geometric mappings.
- **Future Directions:** Transitioning from simple diagnostic reporting to longitudinal temporal analysis, enabling the LLM to track geometric shifts in a patient's vector trajectory over days or months in the ICU for ultimate predictive care.
