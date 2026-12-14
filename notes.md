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

### Next Experiment — Structured Table Serialization

Integrate the previously implemented table extraction, continuation-row merging and row serialization utilities into the processed extraction pipeline.

Evaluate whether explicit header-value associations reduce:

- Incorrect numerical associations.
- Architecture misattribution.
- Metric confusion.
- Incorrect interpretation of experimental comparisons.

Keep the embedding model, generation model, prompt version and evaluation methodology unchanged.
