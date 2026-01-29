# VL-JEPA

A simplified, educational implementation of the [VL-JEPA (Vision-Language Joint Embedding Predictive Architecture)](https://arxiv.org/abs/2512.10942) paper, built on Pytorch.

Refer to the project at https://github.com/JosefAlbers/VL-JEPA.

Adapts the **PaliGemma** VLM into a JEPA architecture (for now).

You need to manually download the paligemma-3b-mix-224 model.
Then, modify the `model_id` in `main_torch.py` to point to your model path.


Supports multi-GPU environments.

Start Command
```shell
accelerate launch --multi_gpu --num_processes=2 vljepa-x86/main_3.py 
```