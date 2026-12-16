# QCeNN-Laya 0.9.0 | Fixed quantum decision circuits

The recommended low-width checkpoint is verified/w7/models/soft.json. Each checkpoint contains 20 schema-specific sets of fixed rotations represented by Householder vectors. These experiments target the Typed Decisions benchmark. They do not implement a general language model. The release runs independently of the earlier hybrid pipeline.

[LRZ setup and replay instructions](LRZ.md) · [Results and limitations](QCeNN-Laya-v090-Results.pdf)

## Run one prediction

Use Python 3.12 (tested on 3.12.16 with Linux CPU). From the unpacked directory run

```bash
python -m pip install -r requirements.txt
python predict.py example.json --width 7 --qasm compiled.qasm
python predict.py example.json --width 8 --arm hard
```

The optional QASM path must be new. Input JSON contains workflow, question and state. See example.json and schemas.json. Widths 6 and 7 support soft only. Width 8 supports soft (default), hard and laya. The output shows sampled counts, predicted label, gate counts and depth. Ties return null. No teacher, trained classical classification head, target probabilities or test files are needed for prediction. The host selects a schema, builds features and loader angles, and pools counts. The decision circuit runs on the Qiskit Aer CPU simulator.

## Reproduce the study

Keep assertions enabled. Use a fresh replay directory on each run. After installing dependencies, the following commands work offline.

```bash
sha256sum --quiet -c SHA256SUMS
for w in 6 7 8; do LAYA_QUBITS=$w python checks.py; done
bash run.sh replay
python compare.py replay
python score_legacy.py legacy_new.json
python legacy_comparison.py
python legacy/train_original.py legacy_fit
```

run.sh uses three concurrent single-thread CPU workers. Each trains on the designated fit partition, selects using validation, freezes a JSON checkpoint, runs shot-based circuit evaluation, then computes paired bootstrap summaries. No GPU or QPU is required. See replay/w7/results/summary.csv and replay/paired.csv. Compare with verified/. To use another checkpoint root, pass --root replay to predict.py. Simulator builds and floating-point libraries may affect results. The legacy scripts separately rescore the old frozen gates on the official set and refit the earlier development model. The default comparison uses the supplied baseline.json and legacy/official.json.

## Protocol

* Four workflows, five questions per case. Shuffle each 300-case training partition with NumPy default_rng(411). Use the first 192 cases to fit and the next 48 to select standard models. Score the final 60 per workflow as development (1,200 decisions). The separate official test has 100 cases per workflow (2,000 decisions). Both evaluations have previously been explored in the project. Neither partition enters these fits or validation. Six and seven qubits were explored after the eight-qubit result.
* soft uses benchmark probabilities and hard uses the one-hot benchmark label. The laya pilot uses only cached Laya probabilities on 24 fit plus 8 validation cases per workflow. Its lower data budget precludes a matched training-target comparison. The benchmark labels are model-generated. Teacher agreement compares unique modes, while accuracy scores the benchmark label. A tied sampled maximum earns zero credit.
* Workflow-specific numerical indicators and text hashing replace the earlier compressed hash. Validation selects mixing and scaling of the deterministic encoder, ridge penalty and singular-value exponent. The normalized input uses a discrete cosine transform and has 56, 120 or 248 feature slots at widths 6, 7 or 8. Ridge initialization is converted into orthonormal rows and then into fixed Householder reflections. Validation compares this initializer and regularized L-BFGS refinements using a sampling-error approximation plus 0.25 times cross-entropy. Both the features and the circuit changed from the earlier model. The gain cannot be attributed to the circuit alone.
* A real amplitude loader precedes K fixed reflections. Each reflection uses the inverse of a state preparation, a zero-state phase flip and the forward preparation, up to global phase. The emitted gates are RY, RZ and CX. All wires are measured once at the end. Every measured integer contributes to its class modulo K. No shots are rejected. The logical CX count is (2^width - 2)(1 + 3K), including loading, before routing or optimization.
* For each model the simulator samples 4,096 shots per decision. Evaluation also saves the premeasurement distribution to verify the circuit against the analytic implementation. This diagnostic and the ridge control never supply the sampled prediction. The five configurations cover 16,000 evaluations and 65,536,000 shots. Bootstrap intervals use 10,000 paired, workflow-stratified case resamples retaining all five questions (seed 8041). They exclude training variation. repeated_sampling.csv uses 128 additional multinomial replicates from each frozen probability law (seed 9401), separate from the Aer shots.
* verified/w*/results contains summaries, per-model freeze hashes, counts, case keys, probability vectors and references. resource_counts.csv reports logical costs by answer count. Model fitting and feature design are classical. The experiment demonstrates a small simulated quantum decision core, with no evidence of a hardware speedup or predictive advantage over ridge.

## Source data and teacher

LocalLLaMA/typed-decisions, revision fab1839aa329dab5429c3084a62b3e96ba2b3113, Apache 2.0 (see Apache-2.0). Training and official test Parquet files are unmodified and renamed after each workflow. example.json and schemas.json are extracted examples and metadata.

https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/fab1839aa329dab5429c3084a62b3e96ba2b3113

The pilot targets in small/ were generated on CPU with convaiinnovations/laya-typed-decisions, revision 4d97aac55f30519d9a992818523e81cd33eedc94. Model weights are omitted. SHA-256 for model.safetensors is 4fa56de72383a9d3efa9cfa78955733c81b9fc8067a587ca4beb82c78107a24e. The 2,000 evaluation distributions in official-teacher.json come from the earlier v0.8 prediction archive, using dataset revision 1d1b030867a4c6c921bd257965c66d0c96c6abce. The case/question keys and reference label indices matched for all 2,000 decisions. Byte identity between dataset revisions was not verified.

https://huggingface.co/convaiinnovations/laya-typed-decisions/tree/4d97aac55f30519d9a992818523e81cd33eedc94

Optional target regeneration in a separate environment used laya 0.3.20, torch 2.15.0+cpu, transformers 4.57.6, huggingface_hub 0.36.0, tokenizers 0.22.2 and safetensors 0.8.0 in addition to the data dependencies. Run the following with a local checkpoint directory. It writes newcache/ separately from the included small/ targets.

```bash
LAYA_CPU_AMP=bf16 python teacher.py /path/to/checkpoint newcache
```

See [the evaluation guide](LRZ.md#live-and-final-evaluation) for the live report and [reference metrics](reference/metrics.csv) for the measured results.

## Automatic Hugging Face release

On main, the [GitHub Actions workflow](https://github.com/vtavakkoli/QCeNN-QML/actions/workflows/laya-hf.yml) validates SHA256SUMS, rebuilds the HTML and CSV from all five sets of committed measurements, and compares them with reference/. The workflow runs on relevant pushes and manual dispatch. This step publishes recorded results and does not train a model.

In GitHub repository Settings → Secrets and variables → Actions, set HF_TOKEN once to a Hugging Face token authorized to create and update vtava/QCeNN-Laya. Keep the token out of Git and logs. After adding it, run the workflow on main. The first upload creates a public model repository. Later uploads refresh the managed files, preserve unrelated files and check the published report and manifest. Inspect latest/metrics.csv, latest/evaluation.html and latest/release.json on the Hub. release.json identifies the Git revision.

Only committed, manifest-listed files and release metadata are staged. Local runs/ are excluded. For new evidence, review the run before replacing the verified inputs, model checkpoints and result files as a consistent set, update MODEL_CARD.md and the PDF if values change, then regenerate the report and checksums from laya-v090 before committing. The following refreshes existing manifest entries only.

```bash
python dashboard.py verified reference
cut -c67- SHA256SUMS | xargs -d '\n' sha256sum > SHA256SUMS.new && mv SHA256SUMS.new SHA256SUMS
python publish_hf.py
```
