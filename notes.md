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

## 11. Experiment 2 — Document Extraction and Preprocessing

### Hypothesis

Improving the representation of prose, tables and equations should improve retrieval quality and answer generation without changing the embedding or generation model.

### Configuration

- Independent variable: document extraction and preprocessing pipeline.
- Reference configuration: generation-v2.
- Prompt version: v2.
- Chunk size: 800 characters.
- Chunk overlap: 120 characters.
- Retrieval k: 8.
- Embedding and generation models remain unchanged.
- Evaluation dataset remains unchanged.

### Basic Text Preprocessing

Implemented preprocessing functions:

- Dehyphenation of words split across lines.
- Horizontal whitespace normalization.
- Excessive newline normalization, including removal of boundary newlines.
- Reconstruction of prose paragraphs by replacing isolated newlines with spaces.

Limitations:

- Dehyphenation may remove legitimate hyphens.
- Whitespace normalization may destroy spatial relationships in structured content.
- Paragraph reconstruction may incorrectly merge headings, table cells and equation fragments.

These transformations should only be applied to appropriate prose blocks.

Implementation and individual testing are complete. Pipeline integration and evaluation are pending.

### Structured Table Extraction

The original plain-text extraction failed to reliably
preserve relationships between table headers and values.

Observations:
- PyMuPDF text blocks do not consistently correspond
  to logical table rows.
- Multiple columns can appear within a single text line.
- Wrapped cell contents can appear as separate rows.

Implementation:
- Native table detection using PyMuPDF find_tables().
- Continuation row reconstruction.
- Row-wise key-value serialization.

Validation:
- Manually inspected extracted tables across the report.
- No missed tables observed.
- No incorrect header-value associations observed.
- No incorrectly merged rows observed.

Limitations:
- Continuation row detection is heuristic-based.
- Serialization assumes a single header row.
- Validation is specific to the current document.

Hypothesis:
Explicit column-value associations should improve
retrieval and generation for table-dependent questions.

Retrieval and generation evaluation is pending.

### Token-aware Chunking Safeguard

Processed extraction initially generated 117 chunks.

Token verification identified two oversized chunks:

- Chunk 98 (page 40): 344 tokens.
- Chunk 103 (page 41): 315 tokens.

Both contained dense numerical tables.

Implementation:
- Dynamically account for special-token overhead.
- Use tokenizer offset mappings.
- Prefer newline and whitespace splitting boundaries.
- Recursively split oversized chunks.
- Preserve original text and page metadata.
- Reassign unique chunk IDs.

Results:
- Total chunks: 119.
- Maximum token count: 251.
- Oversized chunks: 0.
- Duplicate IDs: 0.
- Text preservation validation passed.

Limitations:
- No additional overlap between subchunks.
- Fallback boundaries may split words or numerical values.
- Conditional splitting introduces an additional
  variable into Experiment 2A.

### Pipeline Integration

Pending. The original extraction pipeline and index remain unchanged.

### Results

Pending retrieval and generation evaluation against the v2 reference configuration.

### Experiment Limitations

- Table extraction has been manually validated only on the current report.
- Continuation row reconstruction and prose preprocessing rely on heuristics.
- This experiment combines several extraction and preprocessing changes; its aggregate results will not isolate the contribution of each transformation.
- The evaluation dataset is small and has informed the optimization decisions.

### Conclusion

Pending experimental evaluation.
