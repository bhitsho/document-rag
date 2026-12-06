The problems that we face right now are:
-The equations in the document are split over the lines and lose meaning after extracation.
-The rows of a table are extracted in one line, so they are good, but the columns loose meaning and cant be corresponded with which are which.
-The first row's name continues on the next line (...RoPE / Transformer), so the label is split from its values.
-Hyphenated line breaks. infec- / tion splits a word across lines, which hurts both embedding and exact matching.
-Sections cross page boundaries. §3.4.3 starts on page 8, but its GI equation lands on page 9. If you chunk strictly per page, you split it.
-All the chunks created are super raw, may even cut words in between, tables are hardly recognizable, but the positive being none of the chunks exceed the token limit for embedding for the embedding model we are using.