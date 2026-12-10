The problems that we face right now are:
-The equations in the document are split over the lines and lose meaning after extracation.
-The rows of a table are extracted in one line, so they are good, but the columns loose meaning and cant be corresponded with which are which.
-The first row's name continues on the next line (...RoPE / Transformer), so the label is split from its values.
-Hyphenated line breaks. infec- / tion splits a word across lines, which hurts both embedding and exact matching.
-Sections cross page boundaries. §3.4.3 starts on page 8, but its GI equation lands on page 9. If you chunk strictly per page, you split it.
-All the chunks created are super raw, may even cut words in between, tables are hardly recognizable, but the positive being none of the chunks exceed the token limit for embedding for the embedding model we are using.
-  
    q4 has the formula in its 4th chunk
    q10 does contain a chunk from pg 41 in its rank 2, it doesnt contain a chunk from pg 42 in its top 4
    q13 does not contain any chunk from its expected page 22 in its top 4 chunks
    q14 contains the pg 41 tables' chunk in its top 4th
    and many more
-we can now successfully generate answer with the context provided, although there stil are some discrepencies for questions that solely can be answered from a table only, since the chunks are all over the place, direct ones, multi-passage ones and unanswerable ones hold up pretty well.
-Q13 fails when the question says 'TIFF branch' but succeeds with the table row's own wording, so the problem is vocabulary mismatch, not the model's ability.