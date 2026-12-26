"""Image input for the Qwen3.5 / Qwen3.8 / Qwen4 families (and the Dexter-1 backbone): the vision tower, its
preprocessing and the multimodal rotary positions of the language model.

One tower design in three sizes (S 768 x 12, M 1024 x 24, L 1152 x 27): 16-px patches over a 32-px grid (2 x 2
patches merge into one language-model token), a learned 48 x 48 position table resized to the image's patch grid,
two-axis rotary positions inside the attention, LayerNorm blocks with a tanh-GELU MLP, then a LayerNorm, the 2 x 2
concatenation and a two-layer MLP into the language model's width.

Spec: the model configs and mmproj GGUF metadata (tensor names and shapes), the Qwen2-VL, Qwen2.5-VL and Qwen3-VL
papers. Choices the papers leave open are named options of kindi.vision.ref.Options; the black-box parity sweep
picks them.

Modules: mmproj (weights), preprocess (decode, grid, patches), ref (fp32 CPU tower), mrope (positions)."""
