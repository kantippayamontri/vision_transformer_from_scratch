VLM use only encoder

Step
1. Image to Patches -> like tokenization
2. Patch Embedding
3. Add Positional Encodings -> preserve the order
4. Add [CLS] Token -> special token that represent the whole image -> [CLS] will only use for classification
5. Transformer Encoder Layerse
6. Classificaiton Head