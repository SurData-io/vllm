<!-- markdownlint-disable MD001 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-dark.png">
    <img alt="vLLM" src="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
Easy, fast, and cheap LLM serving for everyone
</h3>

<p align="center">
| <a href="https://docs.vllm.ai"><b>Documentation</b></a> | <a href="https://blog.vllm.ai/"><b>Blog</b></a> | <a href="https://arxiv.org/abs/2309.06180"><b>Paper</b></a> | <a href="https://x.com/vllm_project"><b>Twitter/X</b></a> | <a href="https://discuss.vllm.ai"><b>User Forum</b></a> | <a href="https://slack.vllm.ai"><b>Developer Slack</b></a> |
</p>

🔥 We have built a vLLM website to help you get started with vLLM. Please visit [vllm.ai](https://vllm.ai) to learn more.
For events, please visit [vllm.ai/events](https://vllm.ai/events) to join us.

---

## About

vLLM is a fast and easy-to-use library for LLM inference and serving.

Originally developed in the [Sky Computing Lab](https://sky.cs.berkeley.edu) at UC Berkeley, vLLM has grown into one of the most active open-source AI projects built and maintained by a diverse community of many dozens of academic institutions and companies from over 2000 contributors.

vLLM is fast with:

- State-of-the-art serving throughput
- Efficient management of attention key and value memory with [**PagedAttention**](https://blog.vllm.ai/2023/06/20/vllm.html)
- Continuous batching of incoming requests, chunked prefill, prefix caching
- Fast and flexible model execution with piecewise and full CUDA/HIP graphs
- Quantization: FP8, MXFP8/MXFP4, NVFP4, INT8, INT4, GPTQ/AWQ, GGUF, compressed-tensors, ModelOpt, TorchAO, and [more](https://docs.vllm.ai/en/latest/features/quantization/index.html)
- Optimized attention kernels including FlashAttention, FlashInfer, TRTLLM-GEN, FlashMLA, and Triton
- Optimized GEMM/MoE kernels for various precisions using CUTLASS, TRTLLM-GEN, CuTeDSL
- Speculative decoding including n-gram, suffix, EAGLE, DFlash
- Automatic kernel generation and graph-level transformations using torch.compile
- Disaggregated prefill, decode, and encode

vLLM is flexible and easy to use with:

- Seamless integration with popular Hugging Face models
- High-throughput serving with various decoding algorithms, including *parallel sampling*, *beam search*, and more
- Tensor, pipeline, data, expert, and context parallelism for distributed inference
- Streaming outputs
- Generation of structured outputs using xgrammar or guidance
- Tool calling and reasoning parsers
- OpenAI-compatible API server, plus Anthropic Messages API and gRPC support
- Efficient multi-LoRA support for dense and MoE layers
- Support for NVIDIA GPUs, AMD GPUs, Intel GPUs, and x86/ARM/PowerPC CPUs. Additionally, diverse hardware plugins such as Google TPUs, Intel Gaudi, IBM Spyre, Huawei Ascend, Rebellions NPU, Apple Silicon, MetaX GPU, and more.

vLLM seamlessly supports 200+ model architectures on Hugging Face, including:

- Decoder-only LLMs (e.g., Llama, Qwen, Gemma)
- Mixture-of-Expert LLMs (e.g., Mixtral, DeepSeek-V3, Qwen-MoE, GPT-OSS)
- Hybrid attention and state-space models (e.g., Mamba, Qwen3.5)
- Multi-modal models (e.g., LLaVA, Qwen-VL, Pixtral)
- Embedding and retrieval models (e.g., E5-Mistral, GTE, ColBERT)
- Reward and classification models (e.g., Qwen-Math)

Find the full list of supported models [here](https://docs.vllm.ai/en/latest/models/supported_models.html).

## Getting Started

Install vLLM with [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`:

```bash
uv pip install vllm
vllm download-kernels  # precompiled kernels for faster startup
```

Or [build from source](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html#build-wheel-from-source) for development.

Visit our [documentation](https://docs.vllm.ai/en/latest/) to learn more.

- [Installation](https://docs.vllm.ai/en/latest/getting_started/installation.html)
- [Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart.html)
- [List of Supported Models](https://docs.vllm.ai/en/latest/models/supported_models.html)

## Contributing

We welcome and value any contributions and collaborations.
Please check out [Contributing to vLLM](https://docs.vllm.ai/en/latest/contributing/index.html) for how to get involved.

## Citation

If you use vLLM for your research, please cite our [paper](https://arxiv.org/abs/2309.06180):

```bibtex
@inproceedings{kwon2023efficient,
  title={Efficient Memory Management for Large Language Model Serving with PagedAttention},
  author={Woosuk Kwon and Zhuohan Li and Siyuan Zhuang and Ying Sheng and Lianmin Zheng and Cody Hao Yu and Joseph E. Gonzalez and Hao Zhang and Ion Stoica},
  booktitle={Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles},
  year={2023}
}
```

## Contact Us

<!-- --8<-- [start:contact-us] -->
- For technical questions and feature requests, please use GitHub [Issues](https://github.com/vllm-project/vllm/issues)
- For discussing with fellow users, please use the [vLLM Forum](https://discuss.vllm.ai)
- For coordinating contributions and development, please use [Slack](https://slack.vllm.ai)
- For security disclosures, please use GitHub's [Security Advisories](https://github.com/vllm-project/vllm/security/advisories) feature
- For collaborations and partnerships, please contact us at [collaboration@vllm.ai](mailto:collaboration@vllm.ai)
<!-- --8<-- [end:contact-us] -->

## Media Kit

- If you wish to use vLLM's logo, please refer to [our media kit repo](https://github.com/vllm-project/media-kit)

## SurData 本地 MLA 接入验证

- 已接入可选的 `FLASHINFER_FA2_MLA` Decode，支持目标 SM120 GPU 的单卡
  BF16 因果 MLA，以及分段 CUDA Graph。实机 GLM 已执行候选路径并完成
  生成。当前按同步调度验证，异步长度快照、完整图、MTP 接受与回滚、原压测
  轨迹吞吐仍待验收。
- 已接入可选的 `CUDNN` BF16 Prefill。按实际注意力对数把长段交给
  cuDNN SDPA，短段沿用 FlashAttention。实机 GLM 已执行候选路径并完成
  生成。真实 Coding 64K 四轮吞吐、显存峰值及混合流量回归待验收。
  固定布局 FP8 Prefill 是独立计划。

同拍同输入对照中，FA2 Decode 对 Triton 的相对 L2 最大差为 0.2471%，
cuDNN Prefill 对 FlashAttention 的相对 L2 最大差为 0.0588%，LSE 最大
绝对差为 4.77×10⁻⁶。物理机的 Decode 页表重规划和 Prefill 选路回归均
通过。两条候选各自在一条合成请求中出现生成序列差异，模型质量与原轨迹
吞吐仍需要分别验收。

同步 FA2 候选新增同一批已确认主机长度，省去原先每拍显式读取 GPU 长度。
源文件编译与 lint 已通过。旧版同步候选的 8K 配对和新版物理机复测分别
保留，各版本不混用结果。

已实现独立可选的固定布局 `CUDNN_FP8` Prefill 候选，限定 SM120 和
cuDNN 9.29 / Frontend 1.33 及以上。长单请求的 Q/K/V 在 GPU 上按
E4M3 量化，输出 BF16，并保留 BF16 回退。编译和 lint 已通过，定向
GPU 数值回归、实际模型质量与原轨迹吞吐待验收。
FP8 候选复用 vLLM 的静态量化内核，直接写入保留头部 stride 的
FP8 缓冲区，避免为长序列构造整块 FP32 中间张量。

固定布局 FP8 的 CUDA 张量回归两项通过。实际 GLM 分段图长段测试出现
CUDA 非法地址，已排队启动同步 CUDA 定位。完整模型路径尚未通过验收。
同步 FA2 主机长度候选的数值回归和真实 GLM 分段录图烟测已通过。

固定布局 FP8 的分块合并修复将 BHSD 结果显式转成连续 NHD。
此前转置视图的 head stride 让现有合并内核越界；定向回归加入实际合并，
修复后的真实 GLM 复测已排队。

新增实验性 `FLASHINFER_XQA_MLA`，在 SM120 上直接读取 E4M3 KV。
Q 和 KV 尺度通过 FlashInfer 低层设备参数传递，逐查询因果可见长度
在 GPU 构建。编译、lint 和 1/2/3-query 页表回归已通过。设备尺度
重放、真实 GLM、FP8 KV 数值及吞吐仍待实机验收。

XQA 首次真实模型试跑发现公共 MLA 实现会在进入后端前按静态尺度量化
查询。XQA 已关闭该入口的预量化，保留 BF16 查询供自身的设备量化。
独立 XQA 设备尺度与 scalar CUDA Graph 回放已逐元素对齐，修复后模型
复测待完成。

修复后，XQA 真模与 BF16 Triton 对照均完成实机短跑。三个请求的首个输出
token 一致，完整生成序列一条一致。该运行同时更改 KV 精度和 Decode 后端。
原轨迹整轮吞吐与有代表性的质量对照待验收。

XQA 已允许异步调度，沿用 GPU 上应用草稿回滚后的真实长度。本地编译和
换序回滚测试就绪。异步 MTP 实机对照待完成，已排队的吞吐配置仍使用原
同步版本。

Coding 64K 首轮触及 80 GiB 配额时，FP8 Prefill 的全局 aminmax 为
带 stride 的 V 申请 480 MiB 连续副本。新版按行归约并将编码结果
压成无间隙的 FP8 布局，编译与 lint 已过。全量复测使用 37 GiB GPU
KV 为临时张量保留空间，显存与整轮结果待验收。

FA2 MLA 候选支持至多五条验证 query，用于四草稿试验。已编译并加入
对应页表和因果对照。GPU 数值验证与同轨迹综合吞吐尚待完成。

Coding 64K 的显存回归中，归约和量化的三项 GPU 定向测试通过。36
会话正式组在历史分块回退到 FlashAttention 时又因 V 的等宽填充
申请 640 MiB 失败。已按实际 Q/K 与 V 维度决定是否填充。等宽路径
可以直接使用原 V 并写入预分配的输出。待完成实机选路与结果回归，
以及 34 GiB GPU KV 下的完整四轮验证。

XQA 异步调度已在真实 GLM 的 MTP1 短跑中核对。四条请求合计 192
个输出 token 与同步执行逐 token 一致。两组均提交 103 个草稿 token，
接受 88 个，另外两项 GPU 定向测试通过。异步调度原轨迹吞吐待验收。

去除等宽 FlashAttention V 填充后，模拟 A100 实机的四项定向回归
通过。新增用例在原位输出路径比较 strided V 的历史分块结果和原先
零填充路径，并验证不等宽时仍走填充分支。34 GiB GPU KV 的 Coding
64K 四轮复测已启动，完整吞吐与 SSD 恢复仍待审核。

等宽填充修复叠加 FP8 Prefill 在 34 GiB GPU KV 下完成 Coding 64K
四轮实机回放。144/144 回复成功，108/108 次从 SSD 完整恢复对齐前缀，
HBM 峰值 76.45 GiB，无抢占，实测 34.11 tok/s。XQA FP8 KV 对照正在
同机队列等待。每场景目标和硬件约束见 SurData 的十场景验收表。

固定布局 cuDNN FP8 Prefill 现在优先构建直接写 token-major 输出的
图，合并可以读取连续 NHD。图不支持该 stride 时保留原 head-major
FP8 图及连续化，必要时再走 BF16。每次仍分配独立输出，现有因果语义
和 KV 格式保持一致。编译、lint 和 SM120 物理机定向回归均已通过。
实测日志确认直接写入连续 NHD，6/6 项通过。同权重 64K 四轮配对完成，
输出吞吐从 43.01 到 43.18 tok/s，Mix 累计耗时减少 0.21 秒。
144/144 条成功，108/108 条完成 SSD 恢复，峰值 69.99 GiB，零抢占。
当前最高完整结果距常规档还差 2.82 tok/s，单次配对的收益待重复验证。

Coding 64K 的 XQA E4M3 KV 候选在模拟 A100 的完整四轮回放中完成
144/144 回复，108/108 次从 SSD 恢复。相对 34.11 tok/s 的 BF16 KV
组达到 39.30 tok/s，SSD 读量减少 49.44%，显存峰值 67.25 GiB，
无抢占。同权重无草稿的 32K 批 token 对照达到 39.68 tok/s，提升
0.97%。使用验证通过的另一套 W8A8 权重加 MTP1 后，实测 43.01 tok/s，
草稿接受率 97.53%，144/144 回复及 108/108 次 SSD 恢复均完成。尚差
常规档 2.99 tok/s。同一 W8A8 权重的无草稿正式组为 39.19 tok/s，
两组恢复均完整。启用 MTP1 后综合吞吐提高 9.75%，整轮少 97.92 秒，
纯 Decode 发射间隔累计少 108.70 秒。

API 8K 独立 XQA 的同轨迹全量组采用单草稿时为 748.71 tok/s。仅将
草稿上限提高到 2 后，第二位置接受率为 4.00%，吞吐降到 597.09 tok/s。
设备探测中五查询均通过数值检查，但相较三查询增加 60%–69% 内核耗时，
当前维持三查询实现上限。双槽 GPU n-gram 的同宽对照待跑。

## GLM‑5.3‑Flash 单卡 GGUF 接入

- 已将 GGUF 路径的词嵌入、KDA 和 MLA 投影接入压缩权重加载。MLA 吸收后的 K/V 矩阵由 BF16 权重生成。
- 已修复无稠密 prefill 后端时探测仍分配其上下文投影缓冲的问题。实测原行为在 73,728-token 配置下试图分配 4.25 GiB 并触发 CUDA OOM。
- 单卡已通过单流和 4 并发各 8/8 事实题，以及实际 65,536-token 原轨迹请求的完整推理。
- 为手动指定 KV 显存并启用外部连接器的启动流程补上探测后显存回收。修改文件已通过 Python 编译与 Ruff。
- 已验证 LMCache 0.5.9 MP＋SurFile 冷读。实测配置使用 4,608-token 统一块、BF16 KDA 递归状态、1.125 GiB GPU KV 池和三层压缩专家权重的 CPU 预取。清空两级内存缓存后恢复 9,216 token，读取约 161 MB，冷算、HBM 和 SSD 三路输出一致。原十类场景整轮结果待验收。
