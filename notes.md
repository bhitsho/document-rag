# RAG Project — Development and Experiment Notes

## 1. PDF Extraction Issues

The following problems were identified during PDF text extraction:

- Equations are split across multiple lines and may lose their mathematical meaning after extraction.
- Table rows are generally extracted on a single line, but the relationship between column headers and their corresponding values is lost.
- Long table row labels sometimes continue onto the next line, separating the component name from its corresponding values (e.g., RoPE Transformer).
- Hyphenated line breaks split words across lines, which can negatively affect embeddings and exact matching.
- Sections cross page boundaries. For example, Section 3.4.3 starts on page 8, but its GI equation appears on page 9. Page-based chunking separates these related elements.

## 2. Chunking Observations

### Current configuration

| Parameter | Value |
|---|---|
| Chunk size | 800 characters |
| Chunk overlap | 120 characters |
| Total chunks | 123 |
| Embedding model | all-MiniLM-L6-v2 |
| Embedding token limit | 256 tokens |
| Distance metric | Cosine |

### Observations

- Fixed-character chunking produces raw chunks without considering sentence, word, paragraph or section boundaries.
- Words may be cut in the middle.
- Tables are difficult to interpret because their structure is not preserved.
- Related information may be distributed across different chunks or pages.
- None of the current chunks exceed the embedding model's token limit.

## 3. Retrieval Evaluation — v1

### Results

| Metric | Value |
|---|---:|
| Hit@4 | 93% |
| Hit@8 | 100% |
| MRR@8 | 0.73 |

These are page-level retrieval metrics and do not guarantee that the specific answer-bearing text is present in the retrieved chunks.

### Question-specific observations

- Q4: The chunk containing the NDVI formula is retrieved at rank 4.
- Q10: A chunk from page 41 is retrieved at rank 2, but page 42 is absent from the top 4.
- Q13: No chunk from the expected source page 22 appears in the top 4. At k=8, page 22 appears at rank 5.
- Q14: The chunk containing the comparison table from page 41 appears within the top 4, but page 42 is absent even at k=8.

### Findings

- Direct factual questions generally perform well.
- Questions involving tables, equations and information distributed across multiple pages are more challenging.
- Increasing k improves page-level retrieval coverage but may introduce irrelevant or misleading context.

## 4. Answer Generation — v1

### Configuration

| Parameter | Value |
|---|---|
| Generation model | openai/gpt-oss-20b |
| API provider | Groq |
| Retrieval k | 8 |
| Prompt version | v1 |
| Evaluation questions | 16 |
| Answerable questions | 14 |
| Unanswerable questions | 2 |

### Implemented features

- Context-grounded answer generation.
- Page-level citations.
- Fixed refusal phrase for unavailable information.
- Instructions for handling contradictory evidence.
- Single-question and batch processing modes.
- No-context baseline generation.
- Configurable retrieval k.
- Retrieved context inspection.
- Exception handling and exponential backoff.
- Request throttling and rate-limit handling.
- Structured experiment logging.
- Output file overwrite protection.

## 5. Generation Evaluation — v1

### Evaluation methodology

Each generated answer was manually evaluated against the expected answer and the original report.

Answers were assessed for factual correctness, completeness, citation correctness and appropriate refusal behaviour.

Strict accuracy considers only fully correct answers. Partially correct answers are reported separately.

### Results

| Metric | RAG | No-context |
|---|---:|---:|
| Fully correct | 5 | 1 |
| Partially correct | 7 | 1 |
| Unsuccessful answerable questions | 2 | 12 |
| Correct refusals | 2 | 2 |
| Strict answer accuracy | 35.71% | 7.14% |
| Correct or partially correct | 85.71% | 14.29% |
| Correct refusal rate | 100% | 100% |
| Successful API requests | 16/16 | 16/16 |

### Citation evaluation

- All cited page numbers correspond to pages present in the retrieved context.
- Page-level citation correctness: 8/13 (61.54%).
- Citation existence does not guarantee that the cited page supports the associated claim.
- Citation formatting is inconsistent, including Unicode brackets, non-breaking spaces and multiple page numbers within one citation.

### Baseline observations

- General knowledge questions can be answered without retrieval.
- Most report-specific questions cannot be answered without context.
- The model generally acknowledges missing information rather than inventing report-specific numerical values.
- Some answers speculate about report-specific methodology without sufficient evidence.
- Retrieval substantially improves answer coverage and correctness.

## 6. Generation Failure Analysis

### Answer completeness — Q1 and Q11

The model provides the main answer but omits relevant supporting details or formulas.

### Unsupported additional claims — Q3 and Q8

The model answers the core question correctly but introduces additional claims that are not fully supported by the cited material.

### Contradictory source information — Q5 and Q9

The report contains inconsistencies between different sections and between its numerical tables and written interpretations.

The model reproduces or selects conflicting information without explicitly acknowledging the disagreement, despite being instructed to identify contradictions.

### Numerical association — Q10

The model retrieves relevant numerical values but associates an improvement percentage with the wrong comparison.

This demonstrates that retrieving correct numerical information does not guarantee correct interpretation.

### Vocabulary mismatch — Q13

The expected source page is retrieved at k=8, but the model fails to associate the term "TIFF branch" with the component names used in the table.

An unrelated parameter count from another architecture acts as a distractor.

Control experiment:

- Original question using "TIFF branch": incorrect answer.
- Rephrased question using the table row's component names: correct answer.

This indicates that vocabulary mismatch and entity association contribute to the failure, rather than an inability to interpret the table alone.

### Incomplete retrieval and over-refusal — Q14

The comparison table is retrieved, but the conclusion page is absent from the retrieved context.

The model refuses the entire question instead of answering the supported portion.

The exact contribution of retrieval and generation failures requires chunk-level inspection.

## 7. Key Findings

- High page-level retrieval accuracy does not necessarily translate into high answer accuracy.
- Retrieving a relevant page does not guarantee retrieval of the exact answer-bearing information.
- Raw PDF extraction and fixed-character chunking reduce context quality.
- Tables and equations are particularly vulnerable to information loss during extraction.
- Vocabulary mismatches can prevent the model from associating related information.
- Irrelevant retrieved chunks can introduce misleading numerical information.
- Contradictions within source documents require explicit handling.
- Retrieval improves report-specific question answering significantly compared with the no-context baseline.

## 8. Evaluation Limitations

- The evaluation dataset contains only 16 questions.
- Manual evaluation involves subjective grading decisions.
- Some partially correct answers contain minor rather than fundamental errors.
- Page-level citation verification does not establish exact chunk-level grounding.
- Refusal phrase matching does not detect every semantically valid refusal, especially in baseline mode.
- Different system prompts are used for RAG and baseline generation.
- Results are specific to the current document, embedding model and generation model.
- Generation results may vary across repeated API calls.

## 9. Planned Optimization Experiments

The current configuration and evaluation results will be preserved as generation-v1.

Potential experiments:

- Improve system prompt instructions for completeness, numerical grounding and contradiction handling.
- Remove hyphenated line breaks during preprocessing.
- Preserve words and sentence boundaries during chunking.
- Include section headings in chunks to improve contextual identification.
- Preserve table headers and their relationships with row values.
- Improve equation representation during extraction.
- Experiment with section-aware chunking.
- Compare different retrieval k values.
- Compare different chunk sizes and overlap values.

Each experiment should change one major variable at a time and be evaluated against the reference configuration.

## 10. Experiment 1 — Prompt Optimization

### Hypothesis

A more structured system prompt will improve answer completeness, numerical grounding, contradiction handling and citation consistency without changing retrieval.

### Configuration

- Independent variable: System prompt (v1 → v2).
- Chunk size, overlap, embedding model, generation model, retrieval k and evaluation dataset remain unchanged.
- Retrieved pages and distances are identical across both experiments.
- All 16 API requests completed successfully.

### Results

| Metric | v1 | v2 |
|---|---:|---:|
| Fully correct | 5 | 7 |
| Partially correct | 7 | 6 |
| Unsuccessful answerable questions | 2 | 1 |
| Correct refusals | 2 | 2 |
| Strict accuracy | 35.71% | 50.00% |
| Correct or partially correct | 85.71% | 92.86% |
| Citation correctness | 61.54% | 61.54% |
| Refusal detection on unanswerable questions | 100% | 100% |

### Improvements

- Strict answer accuracy increased by 14.29 percentage points.
- Improved numerical attribution in Q10.
- Improved answer correctness in Q3 and Q8.
- Q13 now refuses rather than incorrectly attributing another architecture's parameters.
- Q14 attempts a partial answer instead of refusing the entire question.
- Both unanswerable questions are correctly refused.

### Remaining issues

- Contradictory source information is not consistently identified.
- Table column associations remain difficult to interpret.
- Numerical ranking errors persist.
- Some answers omit relevant formulas.
- Citation correctness has not improved.
- Citation formatting remains inconsistent.
- Vocabulary mismatch between question terminology and table row labels remains unresolved.

### Experiment limitations

- The initial v2 batch contained incorrect prompt version metadata. A subsequent run with corrected metadata was used for the official evaluation.
- Answers varied between generation runs.
- Only one verified v2 batch is used for the final comparison.
- The evaluation dataset is small and was used to inform prompt design.
- Page-level citation verification does not guarantee chunk-level grounding.

### Conclusion

The hypothesis is partially supported. Prompt optimization improved answer accuracy and partial refusal behaviour, but did not improve citation correctness or reliably resolve conflicting evidence.

Further prompt refinement is deferred in favour of improving document extraction, preprocessing and context representation.

## 11. Experiment 2A — Block-aware Extraction and Text Preprocessing

### Objective

Evaluate whether improving extracted PDF text quality leads to better semantic retrieval, answer accuracy, completeness and grounding.

### Hypothesis

Raw PDF extraction introduces unnecessary line breaks, fragmented words, inconsistent whitespace and poorly formatted structured content.

Cleaning prose while preserving tables, equations and headings may improve the semantic representation of chunks and consequently improve retrieval and generation performance.

### Implementation

#### Prose preprocessing

Implemented the following transformations:

- Repair hyphenated line breaks.
- Normalize horizontal whitespace.
- Normalize consecutive newlines.
- Reconstruct paragraphs by removing unnecessary single line breaks.

Combined these transformations into a reusable `preprocess_prose()` function.

#### Block-aware extraction

Used PyMuPDF dictionary-based extraction to access text blocks, lines, spans, bounding boxes and font sizes.

Implemented heuristic detection of:

- Tables using bounding-box intersection.
- Numbered equations using regular expressions.
- Headings using font-size thresholds.

Preprocessing was applied only to prose blocks. Detected structured content was preserved without prose transformations.

Structured table serialization was not applied in this experiment.

#### Token-aware chunking safeguard

Processed extraction initially generated 117 chunks.

Token verification identified two chunks exceeding the embedding model's 256-token limit:

- Chunk 98, page 40: 344 tokens.
- Chunk 103, page 41: 315 tokens.

Both chunks contained dense numerical tables.

Implemented conditional token-aware splitting using:

- Tokenizer offset mappings.
- Dynamic special-token overhead calculation.
- Preferred newline and whitespace boundaries.
- Recursive splitting.
- Preservation of text and page metadata.
- Unique chunk ID reassignment.

Validation results:

| Metric | Before | After |
|---|---:|---:|
| Chunks | 117 | 119 |
| Maximum tokens | 344 | 251 |
| Oversized chunks | 2 | 0 |
| Token-limit compliance | 98.29% | 100% |

All text preservation and unique ID validation checks passed.

#### Configurable experimental pipeline

Introduced a shared `config.py` to centralize model names, retrieval parameters, collection names and experimental file paths.

Modified indexing, retrieval and evaluation scripts to support independent experimental configurations.

The original baseline collection was preserved.

Added indexing safeguards against:

- Duplicate chunk IDs.
- Oversized chunks.
- Accidental modification of existing collections.

### Experimental Configuration

| Parameter | Baseline | Experiment 2A |
|---|---|---|
| Extraction | Raw text | Block-aware processed text |
| Chunk size | 800 characters | 800 characters |
| Chunk overlap | 120 characters | 120 characters |
| Total chunks | 123 | 119 |
| Embedding model | all-MiniLM-L6-v2 | Unchanged |
| Distance metric | Cosine | Unchanged |
| Retrieval k | 8 | 8 |
| Generation model | openai/gpt-oss-20b | Unchanged |
| System prompt | v2 | v2 |
| Collection | report_chunks | report_chunks_processed |

### Expected Improvements

- Improved semantic coherence of prose chunks.
- Higher relevant-page retrieval rankings.
- Improved answer completeness.
- Reduced extraction-induced ambiguity.
- Prevention of silent embedding truncation.
- Preservation of structured numerical and mathematical information.

### Retrieval Evaluation

Evaluated using the same 16 questions, with retrieval metrics calculated over the 14 answerable questions.

| Metric | Baseline | Experiment 2A |
|---|---:|---:|
| Hit@4 | 92.86% | 92.86% |
| Hit@8 | 100% | 92.86% |
| MRR@8 | Approximately 0.73 | 0.6131 |
| All@8 | — | 75.00% |

Retrieval performance by question type:

| Question type | Hit@4 | Hit@8 | MRR@8 |
|---|---:|---:|---:|
| Direct | 85.71% | 85.71% | 0.5000 |
| Multi-passage | 100% | 100% | 0.7083 |
| Table-number | 100% | 100% | 0.7500 |

The processed collection produced lower measured Hit@8 and MRR@8 despite improved text readability.

### Generation Evaluation

Used the same generation model, v2 system prompt, retrieval k and evaluation questions.

All 16 generation requests completed successfully without API errors or response truncation.

| Metric | Baseline v2 | Experiment 2A |
|---|---:|---:|
| Fully correct | 7 | 8 |
| Partially correct | 6 | 5 |
| Failed answerable questions | 1 | 1 |
| Strict accuracy | 50.00% | 57.14% |
| Correct or partially correct | 92.86% | 92.86% |
| Citation correctness | 61.54% | 64.29% |
| Semantic refusal accuracy | 100% | 50% |
| Standardized refusal compliance | 100% | 0% |

Citation correctness was calculated over substantive responses to answerable questions.

Generation accuracy improved slightly, but refusal reliability deteriorated.

### Observed Improvements

- Q5 reproduced conflicting source wording more faithfully, although the contradiction was not explicitly identified.
- Q8 improved citation grounding for the inverse-MAE fusion equations.
- Q11 included all three requested spectral index formulas.
- Q13 retrieved its annotated relevant page at rank 4 instead of rank 5.
- Q14 correctly identified the configuration with the lowest overall MAE.
- Token-aware splitting prevented oversized chunks from reaching the embedding model.

### Failure Analysis

#### Incomplete retrieval ground truth

Q2 failed the page-level retrieval metric because its annotated source page was absent from the top eight results.

However, manual evaluation identified an alternative potentially valid source page among the retrieved results, and the generated answer was graded as correct.

This suggests that incomplete source-page annotations may produce false negatives in retrieval evaluation.

The original evaluation annotations were retained to preserve comparability. Actual answer-bearing chunk support requires further verification.

#### Numerical and architectural misattribution

Q9 associated an incorrect numerical delta with an ablation component and failed to identify conflicting narrative and tabular evidence.

Q10 confused within-architecture improvements with cross-architecture comparisons.

Q13 incorrectly attributed another architecture's parameter count and general training hyperparameters to the requested branch.

Q14 confused numerical metrics despite correctly identifying the lowest overall MAE.

These failures demonstrate that cleaner prose extraction alone does not resolve structured table interpretation problems.

#### Incomplete multi-page retrieval

Q10 and Q14 did not retrieve the conclusion page required for complete answers.

Retrieving one relevant page does not guarantee sufficient evidence for every component of a question.

#### Refusal failures

Q15 incorrectly substituted a configured epoch count for an unavailable elapsed training duration.

Q16 correctly expressed insufficient information but did not use the prescribed refusal phrase.

The automated refusal detector failed to identify Q16's semantic refusal.

Refusal correctness and refusal-format compliance should therefore be treated as separate evaluation dimensions.

#### Citation failures

Q11 generated a section number as a page citation.

Other answers cited retrieved pages that did not fully support their associated claims.

The presence of a citation does not establish factual grounding.

### Key Findings

1. Human-readable text quality does not necessarily correlate with semantic retrieval quality.

2. Changes in extraction and preprocessing alter chunk boundaries and the surrounding context used to generate embeddings.

3. Improved page-level retrieval rankings do not guarantee correct answer generation.

4. Incomplete ground-truth annotations can distort measured retrieval performance.

5. Cleaner prose alone is insufficient for reliable extraction of numerical relationships from tables.

6. Automated phrase-based refusal detection cannot reliably identify semantic refusals.

7. Retrieval metrics must be evaluated alongside answer accuracy, completeness, grounding and refusal reliability.

### Experiment Limitations

- Block-aware extraction and prose preprocessing were introduced together, preventing isolation of individual transformation effects.
- Conditional token-aware splitting introduced an additional experimental variable.
- Evaluation used only 14 answerable and two unanswerable questions.
- Only one official generation batch per configuration was evaluated, so generation variability was not controlled.
- Evaluation questions were previously used during prompt optimization.
- Page-level retrieval metrics do not verify answer-bearing chunk retrieval.
- Source-page annotations may be incomplete.
- Heading and equation detection use document-specific heuristics.
- Conditional splitting does not introduce additional overlap between newly created subchunks.
- Structured tables and equations remain susceptible to extraction ambiguity.

### Conclusion

Experiment 2A produced mixed results.

Block-aware preprocessing improved text readability and introduced useful safeguards against embedding truncation. Strict answer accuracy increased from 50% to 57.14%.

However, measured retrieval performance declined, overall correct-or-partially-correct accuracy remained unchanged, and refusal reliability deteriorated.

The results do not establish a consistent improvement over the original baseline.

**Decision:** Retain the raw collection as the reference baseline and preserve Experiment 2A as an independent experimental configuration.

## 12. Experiment 2B — Structured Table Serialization

### Objective

Evaluate whether representing PDF tables as explicit header-value pairs improves numerical grounding, architecture identification and answer accuracy.

### Hypothesis

Raw PDF table extraction often separates numerical values from their corresponding row and column labels.

Structured serialization may reduce ambiguity by explicitly associating each value with its metric, architecture or hyperparameter.

### Implementation

Reused the previously implemented table-processing utilities:

- PyMuPDF table detection.
- Continuation-row merging.
- Header-value serialization.

Implemented `get_table_index()` to associate extracted text blocks with detected tables using bounding-box intersection.

Extended `extract_processed_page()` with an optional `serialize_tables` parameter.

The updated extraction pipeline:

- Preserves existing Experiment 2A behaviour when serialization is disabled.
- Identifies blocks belonging to detected tables.
- Serializes each table once.
- Prevents duplication of raw and serialized table content.
- Preserves original table blocks when serialization produces empty text.
- Preserves headings, equations and non-table prose.

Registered the `serialized` experimental configuration in `config.py`.

Integrated conditional token-aware splitting and validation directly into `chunk.py`, eliminating the separate token-correction step.

### Extraction Validation

| Metric | Result |
|---|---:|
| Total report pages | 45 |
| Detected tables | 12 |
| Pages containing tables | 11 |
| Unchanged non-table pages | 34 |
| Non-table page preservation | 100% |

Page 22 was manually inspected to verify correct architecture-hyperparameter associations, continuation-row merging, caption preservation and absence of duplicate table content.

### Experimental Configuration

Experiment 2A served as the direct experimental control.

| Parameter | Experiment 2A | Experiment 2B |
|---|---|---|
| Block-aware extraction | Enabled | Enabled |
| Prose preprocessing | Enabled | Enabled |
| Table serialization | Disabled | Enabled |
| Chunk size | 800 characters | 800 characters |
| Chunk overlap | 120 characters | 120 characters |
| Conditional token splitting | Enabled | Enabled |
| Embedding model | all-MiniLM-L6-v2 | Unchanged |
| Distance metric | Cosine | Unchanged |
| Generation model | openai/gpt-oss-20b | Unchanged |
| System prompt | v2 | v2 |
| Retrieval k | 8 | 8 |
| Collection | report_chunks_processed | report_chunks_serialized |

### Expected Improvements

- Correct numerical row-column associations.
- Reduced architecture misattribution.
- Improved interpretation of model comparison tables.
- Improved extraction of training hyperparameters.
- Reduced confusion between evaluation metrics.

Primary target questions: Q9, Q10, Q13 and Q14.

### Chunking and Indexing Results

| Metric | Experiment 2A | Experiment 2B |
|---|---:|---:|
| Initial chunks | 117 | 119 |
| Final chunks | 119 | 122 |
| Oversized chunks before splitting | 2 | 3 |
| Maximum tokens before splitting | 344 | 378 |
| Maximum tokens after splitting | 251 | 253 |
| Oversized chunks after splitting | 0 | 0 |
| Token-limit compliance | 100% | 100% |

Experiment 2B final chunk statistics:

- Mean token count: 142.13.
- Minimum character length: 138.
- Mean character length: 638.58.
- Maximum character length: 800.
- Chunks below 200 characters: 7 (5.74%).

All unique ID, token-limit and text preservation checks passed.

Successfully indexed all 122 chunks in an independent Chroma collection.

### Retrieval Evaluation

| Metric | Raw baseline | Experiment 2A | Experiment 2B |
|---|---:|---:|---:|
| Hit@4 | 92.86% | 92.86% | 92.86% |
| Hit@8 | 100% | 92.86% | 92.86% |
| MRR@8 | Approximately 0.73 | 0.6131 | 0.5774 |
| All@8 | — | 75% | 75% |

Performance by question type:

| Question type | Exp 2A MRR@8 | Exp 2B MRR@8 |
|---|---:|---:|
| Direct | 0.5000 | 0.4762 |
| Multi-passage | 0.7083 | 0.7500 |
| Table-number | 0.7500 | 0.5833 |

Relative to Experiment 2A:

- Two questions improved their first relevant page ranking.
- Three questions regressed.
- Nine questions remained unchanged.
- Overall MRR decreased by approximately 5.82%.

Table-number questions experienced the largest ranking regression despite being the primary target of the experiment.

### Generation Evaluation

All 16 API requests completed without exceptions. However, one response terminated with `finish_reason="length"`.

| Metric | Raw v2 | Experiment 2A | Experiment 2B |
|---|---:|---:|---:|
| Fully correct | 7 | 8 | 9 |
| Partially correct | 6 | 5 | 4 |
| Failed answerable questions | 1 | 1 | 1 |
| Strict accuracy | 50% | 57.14% | 64.29% |
| Correct or partially correct | 92.86% | 92.86% | 92.86% |
| Citation correctness | 61.54% | 64.29% | 64.29% |
| Semantic refusal accuracy | 100% | 50% | 50% |
| Standardized refusal compliance | 100% | 0% | 0% |
| Truncated responses | 0 | 0 | 1 |

Citation correctness was evaluated using page-level support among substantive responses to answerable questions.

### Observed Improvements

- Q1 included the previously omitted image resampling information.
- Q10 retrieved its first annotated relevant page at a higher rank.
- Q9 correctly extracted several ablation metric values.
- Q15 correctly distinguished elapsed training duration from configured training epochs.
- Structured table content became more interpretable.
- The integrated token-aware safeguard successfully prevented embedding truncation.

### Primary Target Question Evaluation

| Question | Experiment 2A | Experiment 2B |
|---|---|---|
| Q9 | Partially correct | Partially correct |
| Q10 | Partially correct | Partially correct |
| Q13 | Generation failure | Generation failure |
| Q14 | Partially correct | Partially correct |

None of the four primary target questions improved their categorical evaluation grade.

### Failure Analysis

#### Incomplete table evidence — Q9

The model correctly extracted several numerical deltas but omitted important ablation components, failed to identify conflicting narrative and tabular evidence, and generalized individual metric rankings to overall component importance.

Serialized table rows may have been distributed across multiple chunks, resulting in incomplete evidence retrieval.

This explanation requires inspection of the actual retrieved chunks.

#### Experimental context confusion — Q10

The model correctly extracted several MSTFA performance metrics but confused experimental configurations and incorrectly attributed another architecture's fusion mechanism to MSTFA.

The conclusion page remained absent from the retrieved context.

Explicit numerical labels alone were insufficient to eliminate architecture-level ambiguity.

#### Architecture misattribution — Q13

Despite structured serialization of the MSTFA hyperparameter table, the model continued to associate another architecture's parameter count with the requested TIFF branch.

Potential contributing factors include:

- Terminology mismatch between the question and table.
- Incomplete answer-bearing chunk retrieval.
- Missing architectural context.
- Distractor chunks from competing architectures.

Table serialization alone did not resolve this persistent failure.

#### Generation truncation — Q14

The model correctly identified the lowest MAE but terminated before addressing the conclusion.

The API returned `finish_reason="length"` without raising an exception.

The original response was retained and graded partially correct to avoid selectively replacing unsuccessful experimental outputs.

API request success and generation completeness should be evaluated separately.

#### Refusal reliability — Q15 and Q16

Q15 correctly refused to provide unavailable training duration information but did not use the standardized refusal phrase.

Q16 incorrectly generalized observations across cities into a city-specific interpretation of a figure.

Q16 retrieved the same page sequence as Experiment 2A, where it had correctly refused.

This demonstrates the importance of accounting for generation variability when comparing experimental configurations.

### Key Findings

1. Explicit header-value associations improve structural clarity but do not guarantee correct semantic retrieval or answer generation.

2. Table serialization changes text length, chunk boundaries and embedding representations.

3. Page-level retrieval success does not establish that complete table rows were retrieved.

4. Numerical grounding failures can persist even when the underlying table representation is improved.

5. Measured retrieval rankings declined while strict answer accuracy increased across the experiments.

6. Improvements in aggregate accuracy do not necessarily imply improvements in the targeted failure categories.

7. Generation completion status must be monitored independently of API errors.

8. Structure-aware chunking may be necessary to preserve semantic relationships established during serialization.

### Experiment Limitations

- Fixed-size character chunking can fragment serialized table rows.
- Conditional token splitting may introduce additional boundaries without overlap.
- Table serialization changes chunk contents and boundaries, preventing complete isolation of representation effects.
- Bounding-box intersection may misclassify mixed-content text blocks.
- Serialization assumes a single header row and consistent column associations.
- Page-level evaluation does not establish exact chunk-level grounding.
- Source-page annotations remain potentially incomplete.
- Only one official generation batch was evaluated per configuration.
- The evaluation dataset is small and was previously used for prompt optimization.
- Q14's truncated response introduces additional generation-level variability.

### Conclusion

Experiment 2B produced mixed results.

Strict answer accuracy increased from 57.14% to 64.29% relative to Experiment 2A. However, correct-or-partially-correct accuracy, citation correctness and semantic refusal accuracy remained unchanged.

Measured MRR declined from 0.6131 to 0.5774.

None of the four targeted table-dependent questions improved their categorical evaluation grade.

Therefore, structured table serialization has not demonstrated a conclusive improvement in numerical grounding.

### Experimental Decision

Preserve all three experimental collections.

Retain the original raw collection as the reference baseline.

Use serialized extraction as the starting configuration for the next structure-aware chunking experiment because it provides explicit semantic units that can potentially be preserved during chunk construction.

This decision is based on the suitability of the representation for further experimentation, rather than established superiority.

### Next Experiment — Section-aware and Structure-aware Chunking

Investigate chunk construction that preserves:

- Complete paragraphs.
- Section headings and architectural context.
- Complete serialized table rows.
- Equations.
- Embedding token limits.

## 13. Experiment 2C — Complex Table Serialization Repair

### Objective

Correct confirmed table extraction defects identified during Experiment 2B's retrieval diagnostics.

### Diagnostic Findings

Inspection of retrieved chunks revealed three distinct problems:

- Malformed headers and merged numerical cells.
- Fragmentation of semantic units across chunks.
- Missing architectural and hierarchical context.

Inspection of raw PyMuPDF table extraction confirmed that malformed table structures originated from PDF extraction rather than continuation-row merging.

### Implementation

Implemented three functions in `table_utils.py`:

- `repair_merged_headers()`
- `repair_grouped_headers()`
- `repair_table()`

The merged-header repair separates SMAPE and ΔMAE into independent columns.

The grouped-header repair converts the model comparison table into configuration-specific records, separating satellite-only and ensemble-fusion metrics.

Both repairs are schema-aware and preserve the extracted numerical values without hardcoding page numbers or metric values.

Integrated the repairs into the existing extraction pipeline through the `repaired` experimental configuration.

### Validation

| Metric | Result |
|---|---:|
| Tables inspected | 12 |
| Tables repaired | 2 |
| Unchanged tables | 10 |
| Unit tests | Passed |
| Idempotency checks | Passed |
| Column consistency checks | Passed |

Table 5.3 was transformed from six model rows into twelve configuration-specific records.

Manual comparison against the original extracted rows confirmed preservation of numerical values.

### Experimental Configuration

- Extraction mode: repaired
- Collection: report_chunks_repaired
- Embedding model: all-MiniLM-L6-v2
- Generation model: openai/gpt-oss-20b
- Chunk size: 800 characters
- Chunk overlap: 120 characters
- Retrieval k: 8
- Prompt version: v2
- Indexed chunks: 124

Experiment 2B served as the direct experimental control.

### Retrieval Evaluation

| Metric | Raw | Exp 2A | Exp 2B | Exp 2C |
|---|---:|---:|---:|---:|
| Chunks | 123 | 119 | 122 | 124 |
| Hit@4 | 92.86% | 92.86% | 92.86% | 85.71% |
| Hit@8 | 100% | 92.86% | 92.86% | 92.86% |
| MRR@8 | ~0.73 | 0.6131 | 0.5774 | 0.5340 |
| All@8 | N/A | 75% | 75% | 75% |

Relative to Experiment 2B, MRR declined by approximately 7.52%.

Q10's first relevant page rank decreased from 2 to 4.

Q14's first relevant page rank decreased from 2 to 7.

All other answerable questions retained their first-hit rank or miss status.

### Generation Evaluation

All 16 requests completed successfully without API errors or truncated responses.

| Metric | Raw v2 | Exp 2A | Exp 2B | Exp 2C |
|---|---:|---:|---:|---:|
| Fully correct | 7 | 8 | 9 | 8 |
| Partially correct | 6 | 5 | 4 | 5 |
| Failed answerable | 1 | 1 | 1 | 1 |
| Strict accuracy | 50% | 57.14% | 64.29% | 57.14% |
| Correct or partial | 92.86% | 92.86% | 92.86% | 92.86% |
| Semantic refusal accuracy | 100% | 50% | 50% | 100% |
| Refusal phrase compliance | 100% | 0% | 0% | 0% |
| Truncated responses | 0 | 0 | 1 | 0 |

Experiment 2C generation grades are provisional. Independent source-page verification and citation correctness evaluation remain pending.

### Target Question Analysis

**Q9 — Ablation analysis**

Correctly associated SMAPE and ΔMAE values with the retrieved components. However, incomplete table retrieval prevented comprehensive comparison across all ablation variants.

**Q10 — Model comparison**

Correctly associated R², MAE, RMSE and SMAPE values with their corresponding architectures and experimental configurations.

However, the final interpretation incorrectly claimed superiority across all metrics despite reporting contradictory numerical evidence.

This demonstrates that correct numerical extraction does not guarantee correct numerical reasoning.

**Q13 — Architecture-specific hyperparameters**

The model refused to answer instead of incorrectly attributing another architecture's parameter count.

The terminology mismatch between the TIFF branch and its constituent components remains unresolved.

**Q14 — Lowest MAE**

Correctly identified Lightweight ConvLSTM Satellite Only as achieving an MAE of 221.839.

Explicitly acknowledged that the conclusion was unavailable in the retrieved excerpts.

**Q15 and Q16 — Unanswerable questions**

Both responses correctly acknowledged insufficient evidence, restoring semantic refusal accuracy to 100%.

Neither response complied with the standardized refusal phrase.

### Key Findings

1. PDF extraction defects can persist even after structured table serialization.
2. Schema-aware repairs improve document representation and numerical associations.
3. Improved representation does not necessarily improve embedding-based retrieval rankings.
4. Correct numerical extraction and correct reasoning are separate capabilities.
5. Page-level retrieval metrics cannot establish complete evidence availability.
6. Missing architectural context remains an important source of ambiguity.
7. Generation variability limits conclusions drawn from single evaluation batches.

### Limitations

- Repairs are specific to recognized table schemas.
- Arbitrary character-based chunking can still fragment table rows.
- Section and architectural context are not consistently preserved.
- Conclusion retrieval remains incomplete.
- Evaluation uses a small, previously reused question set.
- Only one official generation batch was evaluated per configuration.
- Chunking statistics beyond the final indexed chunk count were not recorded in this evaluation.
- Citation correctness requires further source verification.

### Conclusion

Experiment 2C successfully corrected the identified table extraction defects and improved several numerical associations.

However, aggregate strict answer accuracy and retrieval MRR declined relative to Experiment 2B.

The experiment demonstrates improved input data quality, but does not establish improved overall RAG performance.

### Experimental Decision

Preserve all existing experimental collections.

Retain the raw collection as the original reference baseline.

Use repaired extraction as the starting point for framework-based chunking because it offers a more accurate structural representation of the report.

Conclude custom document-processing experiments and transition to LlamaIndex.

### Next Phase

- LlamaIndex Document and TextNode abstractions.
- Metadata management.
- Sentence-aware chunking.
- Hierarchical node parsing.
- Parent-child retrieval.
- Hybrid retrieval and reranking.
- Comparative evaluation against the custom RAG implementation.

## 14. Experiment 3A — Sentence-Aware Chunking Using LlamaIndex

### Objective

Evaluate whether sentence-aware, token-based chunking improves retrieval
and answer generation compared to fixed-character chunking.

### Implementation

- Introduced LlamaIndex Core without replacing the existing retrieval,
  indexing, embedding or generation pipeline.
- Represented each extracted page as a LlamaIndex Document.
- Assigned document IDs and retained page numbers as metadata.
- Used SentenceSplitter to generate TextNodes.
- Configured SentenceSplitter with the tokenizer of all-MiniLM-L6-v2.
- Converted TextNodes into our existing chunk dictionary format to
  maintain compatibility with the existing indexing pipeline.
- Implemented validation for sequential IDs, empty chunks, page
  coverage and embedding token limits.

### Experimental Configuration

- Extraction: Experiment 2C (repaired tables)
- Input: extracted_pages_repaired.json
- Chunking: LlamaIndex SentenceSplitter
- Chunk size: 180 tokens
- Chunk overlap: 30 tokens
- Embedding model: all-MiniLM-L6-v2
- Maximum embedding sequence length: 256 tokens
- Collection: report_chunks_sentence
- Retrieval k: 8
- Generation model: openai/gpt-oss-20b
- Prompt version: v2
- Evaluation questions: 16

### Chunking Statistics

| Metric | Value |
|--------|------:|
| Documents | 45 |
| Total chunks | 119 |
| Minimum tokens | 25 |
| Maximum tokens | 179 |
| Mean tokens | 136.29 |
| Oversized chunks | 0 |
| Minimum characters | 119 |
| Maximum characters | 1037 |
| Mean characters | 608.67 |
| Chunks below 200 characters | 4 |
| Percentage of short chunks | 3.36% |

All validation checks passed.

### Observations During Chunking

- SentenceSplitter preferentially preserves natural text boundaries,
  resulting in variable-length chunks.
- Chunk size represents a maximum token budget rather than a target
  that every chunk must reach.
- Document metadata is automatically inherited by generated nodes.
- Nodes maintain a reference to their source document.
- Initial testing with the default tokenizer and a chunk size of
  100 tokens split numerical values and table captions.
- Using the MiniLM tokenizer with a chunk size of 180 tokens and an
  overlap of 30 tokens preserved the complete hyperparameter table
  on page 22.
- Sentence-aware chunking does not guarantee preservation of tables
  or numerical values in every case.
- Equations remain garbled because chunking does not repair
  extraction errors.
- Sections spanning multiple pages remain separated.

### Retrieval Evaluation

| Metric | Exp 2A | Exp 2B | Exp 2C | Exp 3A |
|--------|-------:|-------:|-------:|-------:|
| Total chunks | 119 | 122 | 124 | 119 |
| Hit@4 | 92.86% | 92.86% | 85.71% | 100.00% |
| Hit@8 | 92.86% | 92.86% | 92.86% | 100.00% |
| All@8 | 75.00% | 75.00% | 75.00% | 75.00% |
| MRR@8 | 0.6131 | 0.5774 | 0.5340 | 0.7976 |
| Direct MRR@8 | 0.5000 | 0.4762 | 0.4762 | 0.8333 |
| Multi-passage MRR@8 | 0.7083 | 0.7500 | 0.6875 | 0.7083 |
| Table MRR@8 | 0.7500 | 0.5833 | 0.4643 | 0.8333 |

Compared to Experiment 2C:

- Hit@4 improved by 14.29 percentage points.
- Hit@8 improved by 7.14 percentage points.
- MRR@8 improved by approximately 49.36% relative.
- Table MRR@8 improved by approximately 79.47% relative.
- Seven questions improved in retrieval rank, six remained unchanged,
  and one regressed.
- Q2's expected page was retrieved at rank 1 after consistently being
  missed in previous experiments.
- Q13 improved from rank 4 to rank 1.
- Q14 improved from rank 7 to rank 2.
- Q10 continued to miss page 42.
- Multi-passage All@8 remained unchanged at 75%.

### Generation Evaluation

| Metric | Result |
|--------|-------:|
| Fully correct answers | 7/14 |
| Partially correct answers | 6/14 |
| Failed answers | 1/14 |
| Strict answer accuracy | 50.00% |
| Correct or partially correct | 92.86% |
| Citation accuracy | 50.00% |
| Correct semantic refusals | 2/2 |
| Refusals detected programmatically | 1/2 |
| API errors | 0 |
| Truncated responses | 0 |

Despite achieving the strongest retrieval results so far,
Experiment 3A did not improve strict generation accuracy.

### Failure Analysis

#### Q13 — Incomplete Supporting Evidence

Page 22 contains the correct hyperparameter configuration for
WavePyramid + PAConvLSTM + RoPE Transformer.

However, page 21 establishes that this configuration corresponds
to MSTFA's TIFF branch.

Page 22 was retrieved at rank 1, but page 21 was absent from the
retrieved context. The model consequently refused the question.

This demonstrates that retrieving the annotated answer page does
not necessarily provide all information required to establish
the relationship between a question and its answer.

The existing generation_failure label is retained for comparison
with earlier experiments, but incomplete evidence retrieval is
the likely underlying failure mode.

#### Q9 — Conflicting Evidence and Numerical Interpretation

The model correctly extracted several numerical values but
incorrectly ranked Liquid SSM GRU as the most important component.

Both DCG and MoE Linear have larger RMSE increases in Table 5.2.

The response also failed to acknowledge discrepancies between the
ablation table and the narrative analysis.

#### Q10 — Missing Multi-Passage Context

Page 41 was retrieved, but page 42 containing the conclusion
was missing.

The model correctly reported improvements between MSTFA's
satellite-only and ensemble configurations but failed to establish
the requested comparison with Lightweight ConvLSTM.

It also introduced an unsupported claim of statistical significance.

#### Q11 — Page-Level Hits Do Not Guarantee Complete Evidence

Page 8 was retrieved, but the generated response omitted the
NDWI and NDSI formulas.

Further chunk-level inspection is required to determine whether
the formulas were absent from the retrieved chunks, garbled
during extraction, or overlooked during generation.

#### Q14 — Correct Partial Answer

The model correctly identified the satellite-only Lightweight
ConvLSTM as having the lowest MAE of 221.839.

However, page 42 was not retrieved, preventing a comparison
with the conclusion.

The model explicitly identified the missing information instead
of inventing a comparison.

#### Citation Errors

Q3 and Q5 used section identifiers as page citations.

Examples:
- [page 3.5.1]
- [page 3.3]

This indicates a need for explicit citation validation.

#### Refusal Detection

Both unanswerable questions were correctly refused semantically.

However, Q16 was not detected as a refusal by the existing
programmatic refusal check because it did not use the prescribed
refusal phrase.

This demonstrates the limitation of phrase-based refusal detection.

### Limitations of the Evaluation

- Retrieval evaluation is based on expected page numbers rather
  than exact answer-bearing chunks.
- The evaluation contains only 14 answerable questions and
  2 unanswerable questions.
- The tokenizer, chunk size, overlap and splitting strategy changed
  together; their individual contributions were not isolated.
- Generation results are based on one run per experimental
  configuration and may be affected by model variability.
- Citation judgments were checked against the original report,
  but exact chunk-level grounding was not fully verified.

### Conclusion

Sentence-aware, token-based chunking produced the strongest
retrieval performance so far without requiring changes to
the embedding model, vector database or retrieval algorithm.

However, improved page-level retrieval did not translate into
improved generation accuracy.

The principal remaining limitations include incomplete supporting
context, multi-passage retrieval failures, conflicting evidence,
equation extraction errors and invalid citations.

Future improvements should focus on retrieving complete supporting
evidence rather than solely improving retrieval ranks.


## 15. Experiment 3B — Parent-Page Context Expansion

### Objective

Investigate whether expanding retrieved chunks into their complete source
pages improves answer completeness, numerical accuracy and grounding.

### Implementation

- Created context_expansion.py.
- Implemented load_page_lookup() for efficient page-level text access.
- Implemented expand_parent_pages() to replace selected retrieved chunks
  with their complete source pages.
- Used sets to prevent duplicate page expansion.
- Preserved the original retrieval order and unexpanded chunks.
- Integrated optional parent-page expansion into ask.py.
- Added the --expand-parents CLI argument.
- Added argument validation and preserved baseline compatibility.
- Maintained separate metadata for semantic retrieval and expanded context.

### Experimental Configuration

- Extraction: Repaired tables (Experiment 2C)
- Chunking: SentenceSplitter (Experiment 3A)
- Embedding model: all-MiniLM-L6-v2
- Collection: report_chunks_sentence
- Retrieval k: 8
- Parent expansion: Top 3 retrieved chunks
- Generation model: openai/gpt-oss-20b
- Prompt version: v2
- Evaluation questions: 16

No new embeddings or vector database collection were required.

### Context Expansion Strategy

For each question:

1. Retrieve the top 8 chunks using semantic similarity.
2. Identify the unique source pages of the top 3 chunks.
3. Replace chunks belonging to those pages with their complete page text.
4. Remove redundant chunks belonging to expanded pages.
5. Preserve the remaining retrieved chunks.
6. Send the expanded context to the generation model.

Complete parent pages are not embedded again, so they are not constrained
by MiniLM's 256-token embedding limit.

### Additional Evaluation Metadata

- context_pages: Pages represented in the final generation context.
- expanded_pages: Pages expanded into their complete text.
- expand_parents: Number of top-ranked chunks considered for expansion.
- context_characters: Character length of the final context.

Original retrieved_pages and distances are preserved separately.

### Validation

- Normal retrieval without expansion: Passed.
- Parent-page expansion: Passed.
- Duplicate page handling: Passed.
- Expansion greater than retrieval k: Correctly rejected.
- Expansion in no-context mode: Correctly rejected.
- Backward compatibility: Passed.

### Context Expansion Statistics

| Metric | Value |
|--------|------:|
| Mean original retrieved chunks | 8 |
| Mean expanded parent pages | 2.75 |
| Mean final context entries | 6.81 |
| Minimum context characters | 4644 |
| Maximum context characters | 9370 |
| Mean context characters | 6949.69 |

Although the number of context entries decreased due to deduplication,
individual expanded entries contain substantially more text.

Context lengths were not recorded in Experiment 3A, so the relative
increase in context size could not be quantified.

### Retrieval Evaluation

The original retrieved pages and similarity distances were identical
to Experiment 3A for all 16 questions.

| Metric | Exp 3A | Exp 3B |
|--------|-------:|-------:|
| Hit@4 | 100.00% | 100.00% |
| Hit@8 | 100.00% | 100.00% |
| All@8 | 75.00% | 75.00% |
| MRR@8 | 0.7976 | 0.7976 |

Parent-page expansion modifies the context supplied to the generation
model rather than the underlying semantic retrieval results.

### Generation Evaluation

The following results correspond to the second execution of Experiment
3B. The initial execution was excluded from this comparison, so these
results should not be interpreted as an average across multiple runs.

| Metric | Exp 3A | Exp 3B |
|--------|-------:|-------:|
| Fully correct answers | 7/14 | 8/14 |
| Partially correct answers | 6/14 | 5/14 |
| Failed answers | 1/14 | 1/14 |
| Strict answer accuracy | 50.00% | 57.14% |
| Correct or partially correct | 92.86% | 92.86% |
| Citation accuracy | 50.00% | 28.57% |
| Correct semantic refusals | 2/2 | 2/2 |
| Programmatically detected refusals | 1/2 | 0/2 |
| API errors | 0 | 0 |
| Truncated responses | 0 | 0 |

Strict answer accuracy improved by 7.14 percentage points,
while citation accuracy decreased by 21.43 percentage points.

### Failure Analysis

#### Q11 — Improved Same-Page Evidence Retrieval

Experiment 3A correctly explained the relationship between SWIR,
NDVI and mosquito breeding but omitted the NDWI and NDSI_SWIR formulas.

Expanding page 8 into its complete text supplied all three formulas:

- NDVI = (B8 - B4) / (B8 + B4)
- NDWI = (B3 - B8) / (B3 + B8)
- NDSI_SWIR = (B8 - B12) / (B8 + B12)

Experiment 3B correctly answered all requested components.

This demonstrates the usefulness of separating retrieval granularity
from generation context granularity.

#### Q13 — Incorrect Architectural Attribution

The generated response incorrectly attributed the settings of the
Evidential Bayesian Fusion component to MSTFA's TIFF branch.

| Parameter | Correct TIFF Branch | Generated Answer |
|-----------|--------------------|------------------|
| Optimizer | AdamW | AdamW |
| Learning rate | 3e-4 | 2e-4 |
| Epochs | 150 | 100 |
| Early stopping | Patience 40 | None |
| Parameters | ~4.2M | ~520K |

The numerical information was present in the expanded table on page 22,
but page 21, which establishes the TIFF branch's architectural identity,
was not retrieved.

Parent-page expansion alone cannot resolve evidence dependencies
across different pages.

#### Q9 — Improved Interpretation but Unresolved Conflicts

The model correctly identified Wavelet Pyramid Fusion and DCG as
important components according to the narrative analysis.

It also recognized that Hopfield memory and RoPE have relatively
small performance contributions.

However, it failed to acknowledge the disagreement between the
narrative analysis and the numerical ablation table.

Additional context from page 40 may help expose this conflict,
although successful conflict recognition is not guaranteed.

#### Q10 — Incomplete Cross-Model Comparison

The model correctly compared the ensemble configurations of
MSTFA and Lightweight ConvLSTM.

However, it omitted the decrease in Lightweight ConvLSTM's R2
from 0.928 to 0.918 after fusion.

Page 42, which contains the actual conclusion, remained missing.

#### Q14 — Missing Conclusion

The model correctly identified the satellite-only Lightweight
ConvLSTM as having the lowest MAE of 221.839.

However, it incorrectly stated that the conclusion did not claim
that MSTFA achieved the lowest MAE.

This occurred despite the complete comparison table being available
because the conclusion on page 42 was not retrieved.

### Citation Accuracy

Citation accuracy decreased despite the improvement in answer accuracy.

Observed issues include:

- Section identifiers presented as page numbers.
- Non-standard citation delimiters.
- Additional information included inside citation brackets.
- Correct page numbers associated with unsupported claims.

Examples:

- [page 5.3.2]
- 【page 9】
- [page 41, Table 5.4]

Although some citations point to the correct source, they do not
comply with the prescribed [page N] format.

Citation judgments were checked against the original report.
Exact chunk-level grounding was not independently verified for
every unexpanded excerpt.

### Refusal Detection

Both unanswerable questions were correctly refused semantically.

However, neither refusal used the prescribed refusal phrase,
resulting in both being recorded as refused = false.

This confirms the limitations of phrase-based refusal detection.

### Limitations

- Parent-page expansion may introduce irrelevant information.
- Large contexts can increase API token consumption and latency.
- Expanding an entire page does not resolve dependencies across pages.
- Expansion is unconditional for the selected top-ranked chunks,
  regardless of how much additional context is relevant.
- The evaluation contains only 14 answerable questions.
- Generation results may vary across repeated executions.
- Only the second execution was included in the reported comparison;
  the observed improvement is not an estimate of average performance.
- Context characters are only a proxy for actual LLM token consumption.

### Conclusion

Parent-page expansion improved strict answer accuracy from 50.00%
to 57.14% in the selected evaluation run without modifying the
embedding model, retrieval rankings or vector database.

The clearest improvement was Q11, where expanding the complete source
page recovered formulas that were missing from the original context.

However, larger contexts did not consistently improve grounding.
Incorrect numerical attribution, cross-page evidence dependencies
and citation errors remain unresolved.

The experiment demonstrates the distinction between retrieving a
relevant chunk and supplying sufficient evidence for generation.

## 16. Experiment 3C — Adjacent-Page Context Expansion

### Objective

Investigate whether expanding context across page boundaries improves
answer completeness and resolves dependencies between retrieved passages.

### Implementation

- Implemented expand_adjacent_pages() in context_expansion.py.
- Used previously expanded parent pages as expansion anchors.
- Added neighboring pages within a configurable radius.
- Replaced existing partial chunks belonging to neighboring pages
  with their complete page text.
- Prevented duplicate page inclusion.
- Preserved unrelated retrieved chunks and their ordering.
- Handled document boundaries without generating invalid page numbers.
- Prevented recursive expansion of newly added neighboring pages.
- Integrated adjacent-page expansion into single-question and batch modes.
- Added the --adjacent-radius CLI argument and argument validation.

### Experimental Configuration

- Extraction: Experiment 2C (repaired tables)
- Chunking: Experiment 3A (SentenceSplitter)
- Embedding model: all-MiniLM-L6-v2
- Collection: report_chunks_sentence
- Retrieval k: 8
- Parent expansion: Top 3 retrieved chunks
- Adjacent-page radius: 1
- Maximum neighboring pages: 6
- Generation model: openai/gpt-oss-20b
- Prompt version: v2
- Evaluation questions: 16

No new embeddings or vector database collection were required.

### Context Expansion Strategy

1. Retrieve the top 8 chunks using semantic similarity.
2. Expand the unique source pages of the top 3 retrieved chunks.
3. Identify the previous and next pages of each expanded parent.
4. Replace partial chunks belonging to selected neighboring pages
   with their complete page text.
5. Append neighboring pages not already represented.
6. Preserve unrelated retrieved chunks.
7. Supply the final expanded context to the generation model.

The expansion is performed after retrieval and does not modify the
original semantic similarity scores or retrieval rankings.

### Additional Evaluation Metadata

- adjacent_radius: Number of neighboring pages considered in each
  direction from an expanded parent page.
- adjacent_pages: Pages expanded or added through adjacent-page expansion.

Parent-page metadata and original retrieval metadata remain separate.

### Context Expansion Statistics

| Metric | Exp 3B | Exp 3C |
|--------|-------:|-------:|
| Mean original retrieved chunks | 8 | 8 |
| Mean expanded parent pages | 2.75 | 2.75 |
| Mean expanded adjacent pages | 0 | 3.94 |
| Mean final context entries | 6.81 | 9.81 |
| Minimum context characters | 4644 | 6410 |
| Maximum context characters | 9370 | 16264 |
| Mean context characters | 6949.69 | 12693.56 |

The mean context length increased by approximately 82.65% compared
to Experiment 3B.

Character counts are a proxy for context size and do not represent
actual generation model token consumption.

### Retrieval Evaluation

The original retrieved pages and similarity distances remained
identical to Experiments 3A and 3B for all 16 questions.

| Metric | Exp 3A | Exp 3B | Exp 3C |
|--------|-------:|-------:|-------:|
| Hit@4 | 100.00% | 100.00% | 100.00% |
| Hit@8 | 100.00% | 100.00% | 100.00% |
| All@8 | 75.00% | 75.00% | 75.00% |
| MRR@8 | 0.7976 | 0.7976 | 0.7976 |

These metrics describe the original semantic retrieval results,
not the final expanded generation context.

Adjacent-page expansion recovered additional supporting pages
without changing the underlying retrieval algorithm.

### Generation Evaluation

| Metric | Exp 3A | Exp 3B | Exp 3C |
|--------|-------:|-------:|-------:|
| Fully correct answers | 7/14 | 8/14 | 9/14 |
| Partially correct answers | 6/14 | 5/14 | 5/14 |
| Failed answers | 1/14 | 1/14 | 0/14 |
| Strict answer accuracy | 50.00% | 57.14% | 64.29% |
| Correct or partially correct | 92.86% | 92.86% | 100.00% |
| Citation accuracy | 50.00% | 28.57% | 42.86% |
| Correct semantic refusals | 2/2 | 2/2 | 2/2 |
| Programmatically detected refusals | 1/2 | 0/2 | 0/2 |
| API errors | 0 | 0 | 0 |
| Truncated responses | 0 | 0 | 0 |

Experiment 3B refers to the selected second execution.

Compared to Experiment 3B:

- Strict answer accuracy improved by 7.14 percentage points.
- Correct or partially correct answers reached 100%.
- Citation accuracy improved by 14.29 percentage points.
- The number of completely failed answerable questions decreased to zero.
- Mean context length increased by 82.65%.

### Failure Analysis

#### Q13 — Successful Recovery of Cross-Page Evidence

Q13 asks for the training settings and parameter count of the TIFF
branch of MSTFA.

Experiment 3A refused the question despite retrieving page 22 at rank 1.

Experiment 3B incorrectly attributed the hyperparameters of the
Evidential Bayesian Fusion component to the TIFF branch.

Page 21 establishes that the TIFF branch corresponds to the
Wavelet Pyramid Fusion + PA-ConvLSTM + Rotary Temporal Transformer
architecture.

Page 22 contains the corresponding hyperparameter configuration.

Adjacent-page expansion recovered page 21 alongside page 22.

| Parameter | Exp 3B | Exp 3C |
|-----------|--------|--------|
| Optimizer | AdamW | AdamW |
| Learning rate | 2e-4 | 3e-4 |
| Epochs | 100 | 150 |
| Early stopping | None | Patience 40 |
| Parameters | ~520K | ~4.2M |

All five requested values were correctly identified in Experiment 3C.

This demonstrates that answer-bearing information may require
supporting entity relationships from neighboring passages.

However, the response omitted explicit page citations.

#### Q9 — Conflicting Evidence Remains Unresolved

Both pages 39 and 40 were available in their entirety.

The narrative identifies Wavelet Pyramid Fusion as the most important
architectural component, whereas Table 5.2 reports improved numerical
performance when it is replaced by a plain CNN.

The generated answer followed the narrative and failed to explicitly
acknowledge the numerical contradiction.

Since the conflicting evidence was available, incomplete retrieval
is no longer sufficient to explain this failure.

#### Q10 — Conclusion Recovered but Answer Incomplete

Page 42 was successfully recovered through adjacent-page expansion.

The generated response correctly compared the ensemble R2 values:

- MSTFA: 0.929
- Lightweight ConvLSTM: 0.918

It also identified Lightweight ConvLSTM's satellite-only R2 of 0.928.

However, the answer omitted MSTFA's satellite-only R2 of 0.847
and rounded several numerical values from the comparison table.

The remaining problem concerns answer completeness and numerical
precision despite sufficient supporting evidence.

#### Q14 — Comparison Scope

The generated response correctly identified:

- Lightweight ConvLSTM (Satellite Only): MAE = 221.839
- MSTFA Ensemble: MAE = 246.898

The conclusion on page 42 was available.

However, the response did not explicitly acknowledge that MSTFA
has the lowest MAE among ensemble configurations, rather than
among every configuration in the comparison table.

It also cited section 6.1 as though it were a page number.

#### Q11 — Same-Page Improvement Preserved

The model continued to provide all three required formulas:

- NDVI
- NDWI
- NDSI_SWIR

However, unsupported explanatory claims and non-standard citations
remain present.

### Citation Accuracy and Refusal Detection

Citation issues observed:

- Missing explicit page citations.
- Section identifiers used as page numbers.
- Non-standard citation delimiters.
- Unsupported claims associated with otherwise valid citations.

Both unanswerable questions were correctly refused semantically,
but neither used the prescribed refusal phrase.

This demonstrates the continued limitations of phrase-based
refusal detection and the need for separate citation validation.

### Limitations

- Adjacent-page expansion substantially increases context size.
- Neighboring pages may contain irrelevant information.
- Expansion is unconditional for selected parent pages.
- Supporting evidence may exist beyond the configured expansion radius.
- Providing complete evidence does not guarantee correct interpretation.
- Page-level retrieval metrics do not measure exact evidence coverage.
- Citation judgments were checked against the original report, but
  exact grounding was not independently verified for every excerpt.
- The evaluation contains only 14 answerable questions.
- Generation variability limits conclusions drawn from individual runs.

### Conclusion

Adjacent-page expansion successfully resolved a persistent numerical
attribution failure by recovering missing cross-page supporting evidence.

Strict answer accuracy increased to 64.29%, and every answerable
question received at least a partially correct response.

However, the improvement came with an approximately 82.65% increase
in mean context length compared to Experiment 3B.

The remaining challenges increasingly concern how the generation model
interprets available evidence, including numerical precision,
contradiction recognition and citation correctness.

These findings motivate more selective context expansion strategies.

## 17. Experiment 3D: Hierarchical Retrieval with Automatic Parent Merging

### Objective

Evaluate whether hierarchical retrieval with automatic parent
merging can provide sufficient contextual information while
reducing unnecessary context compared to manual parent-page
and adjacent-page expansion.

### Implementation

- Used LlamaIndex HierarchicalNodeParser with two hierarchy levels.
- Parent chunk size: 1024 tokens, overlap: 0.
- Leaf chunk size: 180 tokens, overlap: 30.
- Generated 164 nodes from 45 report pages:
  - 45 parent nodes.
  - 119 leaf nodes.
- Stored all nodes and their relationships in SimpleDocumentStore.
- Embedded and indexed only leaf nodes in ChromaDB.
- Maximum leaf token count: 179.
- Maximum parent token count: 813.
- Parent nodes are not embedded, so their lengths may exceed
  the embedding model's token limit.
- Used AutoMergingRetriever to replace sufficiently represented
  child nodes with their parent.
- Initial retrieval k: 8.
- Merge threshold: 0.5.
- Generation prompt: v2.
- Manual parent and adjacent-page expansion disabled.
- Preserved original retrieval results separately from merged
  context results.
- Recorded similarity scores separately from cosine distances.

### Retrieval Results

Original leaf retrieval achieved:

- Hit@4: 100%.
- Hit@8: 100%.
- All@8: 75%.
- MRR@8: 0.7976.

These results match Experiment 3A on the evaluation dataset.

### Generation Results

Across 14 answerable questions:

- Correct: 8.
- Partially correct: 4.
- Generation failures: 2.
- Strict accuracy: 57.14%.
- Correct or partially correct: 85.71%.
- Citation correctness: 5/14 (35.71%).

Both unanswerable questions received valid semantic refusals.
Neither refusal matched the exact configured refusal phrase.

### Context Statistics

Across all 16 questions:

- Mean context length: 5035 characters.
- Mean final context entries: 6.81.
- Mean returned parent nodes: 1.94.
- Parent nodes occurred in 14 of 16 queries.
- Context reduction compared to Experiment 3B: 27.55%.
- Context reduction compared to Experiment 3C: 60.33%.

Some returned parent nodes replaced a single child containing
identical text, so a parent replacement does not necessarily
indicate additional contextual information.

### Observations

- Automatic merging recovered the required formulas for Q11
  by expanding relevant leaf nodes into their parent nodes.

- Q13 failed because the hyperparameter table is on page 22,
  while the TIFF branch's architectural description is on
  page 21. These pages belong to different parent nodes.

- Q10 and Q14 remained incomplete because retrieval did not
  include page 42, which contains the conclusion.

- Automatic parent merging improves context completeness
  within parent boundaries but cannot independently recover
  missing cross-parent relationships.

- Q9 returned an empty response with finish_reason="length"
  despite having no recorded API error. This exposed a
  limitation in the existing response validation logic.
  The failure was retained in the evaluation results.

- Citation formatting and factual attribution remain
  inconsistent despite the improved retrieval structure.

### Limitations

- Hierarchical retrieval currently respects page boundaries.
- The merge threshold depends on retrieved child coverage,
  which does not necessarily reflect evidence completeness.
- Original and merged retrieval currently require separate
  vector searches.
- Empty and truncated generation responses are not retried.
- Evaluation uses a small, fixed question set and a single
  generation run for this experimental configuration.

### Conclusion

Hierarchical auto-merging substantially reduces context size
compared to manual adjacent-page expansion, but does not
outperform Experiment 3C in answer accuracy.

Experiment 3C remains the strongest configuration for answer
quality among the evaluated runs. Experiment 3D provides a
more context-efficient alternative, but requires improvements
in cross-parent retrieval and generation reliability.

## 18. Experiment 3E: Hybrid Retrieval with Reciprocal Rank Fusion

### Objective

Evaluate whether combining dense semantic retrieval with sparse
lexical retrieval improves retrieval coverage, relevance ranking
and grounded answer generation.

### Implementation

- Reused 119 sentence-aware chunks from Experiment 3A.
- Dense retrieval used the existing MiniLM embeddings and ChromaDB.
- Sparse retrieval implemented using rank_bm25.BM25Okapi.
- Sparse tokenization used case folding and regex-based word extraction.
- Verified identical chunk IDs, text and page metadata across both
  retrieval systems.
- Implemented Reciprocal Rank Fusion using normalized chunk IDs.
- Preserved original dense ranks, distances, sparse ranks, BM25
  scores and final RRF scores.
- Candidate depth: 20 chunks per retriever.
- Final retrieval depth: 8 chunks.
- RRF constant: 60.
- Both retrievers contributed equally to fusion.
- Generation prompt: v2.
- Manual context expansion and automatic parent merging disabled.
- Added separate retrieval strategy arguments to eval_retrieval.py
  and ask.py.

### Retrieval Results

| Metric | Dense (3A) | BM25 | Hybrid (3E) |
|---|---:|---:|---:|
| Hit@4 | 100% | 71.43% | 100% |
| Hit@8 | 100% | 85.71% | 100% |
| All@8 | 75% | 50% | 75% |
| MRR@8 | 0.7976 | 0.6471 | 0.6964 |

Hybrid retrieval maintained the same overall page coverage as
dense retrieval but reduced mean reciprocal rank.

Direct-question MRR increased from 0.8333 to 0.8571, while
multi-passage and table-number question MRR decreased.

### Generation Results

Across 14 answerable questions:

- Correct: 7.
- Partially correct: 4.
- Generation failures: 3.
- Strict accuracy: 50%.
- Correct or partially correct: 78.57%.
- Citation correctness: 7/14 (50%).

Both unanswerable questions received correct exact refusals.

All 16 requests completed with finish_reason="stop".

Mean context length: 4980.25 characters.

### Observations

- Dense and sparse retrieval exhibited complementary behavior.
  For Q10, dense retrieval recovered page 41 while sparse
  retrieval recovered page 42. Hybrid retrieval included both.

- Complete multi-passage coverage remained unchanged because
  hybrid retrieval recovered the missing page for Q10 but lost
  page 40 for Q9.

- RRF can promote moderately ranked chunks appearing in both
  retrieval lists above highly ranked chunks appearing in only
  one list.

- Increasing candidate depth from 8 to 20 did not resolve Q13
  and promoted additional unrelated architectural descriptions.

- Q4 received an incorrect refusal despite page 8 appearing at
  rank 1. Page-level metrics cannot establish whether the
  precise answer-bearing chunk was retrieved.

- Q10 remained incomplete despite improved page coverage,
  demonstrating that retrieval improvements do not guarantee
  complete answer generation.

- Q13 and Q14 exhibited incorrect numerical and architectural
  attribution.

- Q11 omitted two required formulas despite retrieval of its
  expected source pages.

### Limitations

- Regex tokenization may separate decimal numbers and technical
  identifiers.
- BM25 depends on lexical overlap and may retrieve unrelated
  architectures sharing terminology.
- Equal-weight RRF discards original score magnitudes and
  rewards agreement between retrievers.
- Page-level evaluation does not directly measure answer-bearing
  chunk retrieval.
- The evaluation dataset is small and results represent a
  single generation run.

### Conclusion

Hybrid retrieval expanded the diversity of retrieved evidence
but did not outperform standalone dense retrieval in ranking
metrics or answer accuracy on the current evaluation dataset.

The results motivate a second-stage relevance-ranking model
that directly evaluates question-chunk relevance rather than
relying solely on independent retrieval ranks.

Cross-encoder reranking will be investigated next.

## 19. Experiment 3F: Cross-Encoder Reranking

### Objective

Investigate whether a second-stage relevance model can improve
hybrid retrieval by directly scoring question-chunk pairs
instead of relying solely on reciprocal rank fusion.

### Implementation

- Reused the sentence-aware chunks from Experiment 3A.
- Retained dense and BM25 hybrid retrieval from Experiment 3E.
- Used cross-encoder/ms-marco-MiniLM-L6-v2 for reranking.
- Retrieved 20 candidates per retrieval branch.
- RRF constant: 60.
- Retained 20 fused candidates for reranking.
- Selected the final 8 chunks by descending cross-encoder score.
- Preserved original ranks, retrieval scores, candidate IDs
  and final reranking scores.
- Initialized the reranker once per execution.
- Generation prompt: v2.
- Manual context expansion and automatic parent merging disabled.

### Retrieval Results

Using the original benchmark annotations:

| Metric | Dense (3A) | Hybrid (3E) | Reranked (3F) |
|---|---:|---:|---:|
| Hit@4 | 100% | 100% | 92.86% |
| Hit@8 | 100% | 100% | 100% |
| All@8 | 75% | 75% | 100% |
| MRR@8 | 0.7976 | 0.6964 | 0.8000 |

Cross-encoder reranking improved MRR relative to hybrid
retrieval by 14.88% and achieved complete page coverage
for all four annotated multi-passage questions.

### Benchmark Annotation Correction

During analysis, page 21 was identified as necessary evidence
for Q13 because it establishes the relationship between the
MSTFA TIFF branch and the architecture named in the page 22
hyperparameter table.

Page 21 was subsequently added to Q13's source_pages.

Under the updated annotation, Experiment 3F would achieve:

- Hit@4: 100%.
- Hit@8: 100%.
- MRR@8: 0.8571.

The original metrics are retained for historical comparison.
Previous experiments must be recalculated using the updated
annotations before comparing revised metrics.

### Generation Results

Across 14 answerable questions:

- Correct: 7.
- Partially correct: 6.
- Generation failures: 1.
- Strict accuracy: 50%.
- Correct or partially correct: 92.86%.
- Citation correctness: 6/14 (42.86%).

Both unanswerable questions received valid semantic refusals.
One matched the exact configured refusal phrase.

All 16 API requests completed with finish_reason="stop".

Mean context length: 4977.63 characters.

Context reduction compared with Experiment 3C: 60.79%.

### Observations

- Reranking recovered both necessary source pages for Q13.
  The architecture-description chunk moved from RRF rank 13
  to reranked position 1.

- Q13 was answered correctly without manual context expansion.

- All four annotated multi-passage questions achieved complete
  page-level coverage.

- Generation failures decreased from three in Experiment 3E
  to one in Experiment 3F without increasing context size.

- Q14 exposed a structured-data chunking limitation.
  The value 246.898 was truncated to 246 at a chunk boundary,
  causing the LLM to report a nonexistent numerical conflict.

- Q4 contained the correct NDVI equation but incorrectly
  identified the B8 spectral band.

- Citation formatting, numerical attribution, answer
  completeness and contradiction handling remain inconsistent.

- High cross-encoder relevance scores do not guarantee
  question answerability, as demonstrated by Q16.

### Limitations

- Reranking cannot recover evidence absent from its candidate pool.
- Cross-encoder inference introduces additional computational cost.
- Sentence-aware chunking can still split structured numerical data.
- Page-level retrieval metrics do not establish complete evidence
  coverage at the chunk level.
- The evaluation dataset is small, and generation results
  represent a single run per experimental configuration.

### Conclusion

Cross-encoder reranking improves hybrid retrieval relevance
and multi-passage coverage.

Although strict generation accuracy remains unchanged relative
to Experiment 3E, the number of failed answers decreases
substantially.

Experiment 3C remains the strongest configuration by answer
quality, while Experiment 3F provides a substantially more
context-efficient alternative.

Further improvements should focus on evidence completeness,
citation validation and grounded generation rather than
introducing additional retrieval architectures.

## 20. Generalized RAG Engine

Implemented a reusable RAGEngine class supporting:
- Document-specific retrieval.
- Shared embedding model and LLM client.
- Standard mode: dense retrieval with parent and adjacent page expansion.
- Precision mode: dense and BM25 retrieval, RRF fusion and cross-encoder reranking.
- Lazy reranker initialization.
- Document-specific BM25 caching.
- Grounded answer generation using prompt v3.
- Structured responses containing answers, retrieval metadata and source excerpts.

Validation:
- Answerable questions successfully answered in both modes.
- Unanswerable question correctly refused in both modes.
- Physical PDF page numbering preserved.
- BM25 resources successfully reused across requests.

## 21. FastAPI Backend

Implemented a REST API exposing the generalized RAG pipeline.

Endpoints:
- GET /health
- GET /documents
- POST /documents
- GET /documents/{document_id}
- GET /documents/{document_id}/pdf
- POST /ask

Features:
- Shared RAG engine initialized through application lifespan.
- PDF upload with file type and size validation.
- Temporary file management.
- Persistent document storage and duplicate detection.
- Original PDF access using physical page numbers.
- Pydantic request validation.
- Standard and Precision retrieval modes.
- HTTP error handling for invalid requests and LLM API failures.

The API separates document management, retrieval and generation
from the frontend.

## 22. Streamlit Frontend

Implemented an interactive document question-answering interface
communicating with the FastAPI backend through HTTP requests.

Features:
- Backend connectivity checks.
- PDF upload and indexing.
- Persistent document selection.
- Standard and Precision retrieval modes.
- Configurable retrieval depth.
- Document-specific session chat histories.
- Clickable page citations.
- Original PDF access.
- Expandable retrieved source excerpts.
- Retrieval scores and context statistics.
- Refusal and API error display.
- Document-specific chat clearing.

All frontend integration tests passed.

Current limitations:
- Chat history is session-specific.
- Questions are answered independently.
- Scanned PDFs do not have OCR support.
- Equation extraction remains imperfect.
- Complex tables may be incorrectly extracted.
- Citation links do not guarantee factual support.
- Application is designed for local, single-user operation.