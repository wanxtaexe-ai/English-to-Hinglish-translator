# Current Limitations (Honest Status)

This project follows a strict no-fake-AI policy. The following limitations are explicitly acknowledged:

## Unavailable Right Now

1. **No Trained Neural Translation Model**:
   - The current environment has 2 vCPUs, ~3.72 GiB RAM, 0 swap, no GPU, and no access to Hugging Face Hub.
   - Therefore, `UnconfiguredNeuralBackend` is active by default and returns `status="model_unavailable"` with `translation=None`.
   - Real English → Roman Hinglish translation will become available once a curated Roman Hinglish dataset is assembled and a model is fine-tuned on external GPU hardware (or a compatible quantized open-source checkpoint is trained and connected via a `ModelBackend` adapter).

2. **No Fabricated Performance Benchmarks**:
   - No Android APK size, on-device Android RAM consumption, or neural inference latency numbers are claimed because no neural model is trained and no Android device run has been measured yet.
   - Only directly measured metrics (static PWA asset byte sizes, test timings, and sandbox resource readings) are reported.

3. **Heuristic Limits of Context-Only Gender Detection**:
   - Lightweight pattern-based gender cues intentionally avoid guessing from names and only act on explicit contextual evidence.
   - Subtle discourse-level or visual gender cues (such as off-screen character appearance in video) require either explicit character profiles or manual user selection in the UI.

4. **Extractive Compression Limits**:
   - `MemoryCompressor` uses fast extractive salience scoring so it runs with minimal CPU and zero LLM dependency on low-end phones.
   - Once a lightweight on-device or self-hosted model is available, an optional neural summarizer can be plugged behind the same interface for richer long-arc episode/series summaries.
